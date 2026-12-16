"""Core CSCG EM and Viterbi with deterministic posterior-mean updates."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from time import perf_counter
from typing import Annotated, Any, Callable, Literal

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import DTypeLike
from pydantic import (
    ConfigDict,
    Field,
    validate_call,
)
from pydantic.dataclasses import dataclass as pydantic_dataclass

from .cscg_shared import (
    BoolLike,
    FloatLike,
    IntLike,
    NonNegFloat,
    NonNegInt,
    PositiveInt,
    _forward_pass_masked_dense_from_padded,
    _pad_transition_matrix_forward,
    _segment_device_layout,
    _soft_viterbi_decode_arrays,
    _soft_viterbi_forward_pass,
    _state_likelihoods_from_evidence,
    _viterbi_decode_arrays,
    _viterbi_forward_pass_dense_from_padded,
    build_transition_support,
    build_transition_support_soft_evidence,
    clone_counts_for_state_count,
    clone_mask,
    clone_starts,
    default_emission_matrix,
    eval_bps,
    forward_pass_masked_dense,
    has_equal_clones,
    is_soft_evidence,
    normalize_n_clones,
    predict_next_observation,
    state_emission_ids,
    validate_ids,
    validate_num_splits,
    validate_sequence_pair,
    validate_soft_evidence,
    viterbi_decode_with_bps,
)

PositiveFloat = Annotated[FloatLike, Field(gt=0)]
EmBackwardMode = Literal["dense_update", "global_scan", "bucketed_vmap", "bucketed_scan"]


@pydantic_dataclass(frozen=True, config=ConfigDict(arbitrary_types_allowed=True, extra="forbid"))
class CscgEmConfig:
    """Configuration for ``cscg_em``."""

    n_clones: Any
    tau_init: FloatLike
    tau_train: NonNegFloat
    sparse_transition_support: BoolLike = True
    n_iter: NonNegInt = 400
    term_early: BoolLike = False
    em_score_tol: NonNegFloat = 0.0
    iteration_offset: NonNegInt = 0
    em_backward_mode: EmBackwardMode = "dense_update"
    num_splits: PositiveInt = 1
    seed: IntLike = 0
    eval_every: NonNegInt = 0
    verbose_every: NonNegInt = 10
    active_state_threshold: FloatLike = 1.0
    soft_active_threshold: NonNegFloat = 0.0


@pydantic_dataclass(frozen=True, config=ConfigDict(arbitrary_types_allowed=True, extra="forbid"))
class CscgViterbiConfig:
    """Configuration for ``cscg_viterbi``."""

    n_clones: Any
    tau_init: FloatLike
    tau_train: NonNegFloat = 0.0
    sparse_transition_support: BoolLike = True
    n_iter: NonNegInt = 10
    term_early: BoolLike = True
    iteration_offset: NonNegInt = 0
    num_splits: PositiveInt = 1
    seed: IntLike = 0
    eval_every: NonNegInt = 0
    verbose_every: NonNegInt = 1
    active_state_threshold: FloatLike = 1.0
    soft_active_threshold: NonNegFloat = 0.0


@dataclass(frozen=True)
class CscgEmProgress:
    """One progress sample emitted by ``cscg_em``'s callback."""

    iteration: int
    iteration_elapsed_s: float
    train_bps: float
    eval_bps: float | None
    active_states: int | None
    train_score: float | None = None
    train_score_delta: float | None = None


@dataclass(frozen=True)
class CscgViterbiProgress:
    """One progress sample emitted by ``cscg_viterbi``'s callback."""

    iteration: int
    iteration_elapsed_s: float
    viterbi_path_bps: float
    eval_bps: float | None
    active_states: int | None
    viterbi_score: float | None = None
    viterbi_score_delta: float | None = None


@dataclass(frozen=True)
class CscgEmResult:
    """Result of an EM fit."""

    T: jax.Array
    counts: jax.Array
    transition_support: jax.Array
    train_bps_history: list[float]
    eval_bps_history: list[float]
    eval_iters: list[int]
    active_states: int
    elapsed: float
    em_backward_mode_used: EmBackwardMode


@dataclass(frozen=True)
class ViterbiResult:
    """Result of a hard-Viterbi transition fit."""

    T: jax.Array
    counts: jax.Array
    states: jax.Array
    transition_support: jax.Array
    viterbi_path_bps_history: list[float]
    eval_bps_history: list[float]
    eval_iters: list[int]
    active_states: int
    elapsed: float


@dataclass(frozen=True)
class _EventMap:
    event_ids: jax.Array
    event_triples: jax.Array


@dataclass(frozen=True)
class _EventBuckets:
    transition_bucket_ids: jax.Array
    transition_local_ids: jax.Array
    bucket_triples: tuple[jax.Array, ...]
    bucket_shapes: tuple[tuple[int, int], ...]

    @property
    def n_buckets(self) -> int:
        return len(self.bucket_shapes)


@dataclass(frozen=True)
class _SplitEmParams:
    T: jax.Array
    pi: jax.Array
    starts: jax.Array
    clone_mask: jax.Array
    max_clones: int


def _pad_transition_matrix(T: jax.Array, max_clones: int) -> jax.Array:
    """Pad dense state-space T enough for max-clone dynamic slices."""
    return jnp.pad(T, ((0, 0), (0, max_clones), (0, max_clones)))


def _dense_transition_block_padded(
    T_padded: jax.Array,
    starts: jax.Array,
    action: jax.Array,
    src_observation: jax.Array,
    dst_observation: jax.Array,
    *,
    max_clones: int,
) -> jax.Array:
    """Slice `(src_clone, dst_clone)` from a dense state matrix padded once."""
    return jax.lax.dynamic_slice(
        T_padded[action, :, :],
        (starts[src_observation], starts[dst_observation]),
        (max_clones, max_clones),
    )


@partial(jax.jit, static_argnames=("n_actions", "n_states"))
def _event_counts_to_dense_counts_masked(
    event_counts: jax.Array,
    event_triples: jax.Array,
    starts: jax.Array,
    clone_mask: jax.Array,
    *,
    n_actions: int,
    n_states: int,
) -> jax.Array:
    max_clones = clone_mask.shape[-1]
    clone_offsets = jnp.arange(max_clones, dtype=jnp.int32)
    actions = event_triples[:, 0]
    src_observations = event_triples[:, 1]
    dst_observations = event_triples[:, 2]
    src = jnp.minimum(starts[src_observations, None] + clone_offsets[None, :], starts[src_observations + 1, None] - 1)
    dst = jnp.minimum(starts[dst_observations, None] + clone_offsets[None, :], starts[dst_observations + 1, None] - 1)
    src_mask = clone_mask[src_observations].astype(event_counts.dtype)
    dst_mask = clone_mask[dst_observations].astype(event_counts.dtype)
    masked_counts = event_counts * src_mask[:, :, None] * dst_mask[:, None, :]
    counts = jnp.zeros((n_actions, n_states, n_states), dtype=event_counts.dtype)
    return counts.at[actions[:, None, None], src[:, :, None], dst[:, None, :]].add(masked_counts)


def _add_bucketed_xi(
    bucket_counts: tuple[jax.Array, ...],
    bucket_id: jax.Array,
    local_event_id: jax.Array,
    xi_t: jax.Array,
    *,
    bucket_shapes: tuple[tuple[int, int], ...],
) -> tuple[jax.Array, ...]:
    branches = []
    for bucket_index, (src_size, dst_size) in enumerate(bucket_shapes):

        def branch(
            operand: tuple[tuple[jax.Array, ...], jax.Array, jax.Array],
            *,
            bucket_index: int = bucket_index,
            src_size: int = src_size,
            dst_size: int = dst_size,
        ) -> tuple[jax.Array, ...]:
            counts_tuple, local_id, xi = operand
            updated = counts_tuple[bucket_index].at[local_id].add(xi[:src_size, :dst_size])
            return counts_tuple[:bucket_index] + (updated,) + counts_tuple[bucket_index + 1 :]

        branches.append(branch)

    return jax.lax.switch(bucket_id, branches, (bucket_counts, local_event_id, xi_t))


def _bucketed_backward_step(
    T_padded: jax.Array,
    starts: jax.Array,
    clone_mask: jax.Array,
    bucket_shapes: tuple[tuple[int, int], ...],
    carry: tuple[jax.Array, tuple[jax.Array, ...]],
    step_inputs: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
) -> tuple[tuple[jax.Array, tuple[jax.Array, ...]], None]:
    beta_next_hat, counts_acc = carry
    bucket_id, local_event_id, a_t, x_t, x_next, alpha_t, c_t = step_inputs
    max_clones = clone_mask.shape[-1]
    block = _dense_transition_block_padded(
        T_padded,
        starts,
        a_t,
        x_t,
        x_next,
        max_clones=max_clones,
    )
    src_mask = clone_mask[x_t].astype(T_padded.dtype)
    dst_mask = clone_mask[x_next].astype(T_padded.dtype)
    safe_c_t = jnp.maximum(c_t, jnp.finfo(T_padded.dtype).tiny)
    weighted_beta = dst_mask * beta_next_hat
    xi_t = alpha_t[:, None] * block * weighted_beta[None, :] / safe_c_t
    beta_t_hat = (block @ weighted_beta) * src_mask / safe_c_t
    counts_acc = _add_bucketed_xi(
        counts_acc,
        bucket_id,
        local_event_id,
        xi_t,
        bucket_shapes=bucket_shapes,
    )
    return (beta_t_hat, counts_acc), None


@partial(jax.jit, static_argnames=("bucket_shapes", "n_actions", "n_states"))
def _bucket_counts_to_dense_counts(
    bucket_counts: tuple[jax.Array, ...],
    bucket_triples: tuple[jax.Array, ...],
    starts: jax.Array,
    *,
    bucket_shapes: tuple[tuple[int, int], ...],
    n_actions: int,
    n_states: int,
) -> jax.Array:
    dtype = bucket_counts[0].dtype
    counts = jnp.zeros((n_actions, n_states, n_states), dtype=dtype)
    for counts_bucket, triples_bucket, (src_size, dst_size) in zip(bucket_counts, bucket_triples, bucket_shapes):
        src_offsets = jnp.arange(src_size, dtype=jnp.int32)
        dst_offsets = jnp.arange(dst_size, dtype=jnp.int32)
        actions = triples_bucket[:, 0]
        src_observations = triples_bucket[:, 1]
        dst_observations = triples_bucket[:, 2]
        src = starts[src_observations, None] + src_offsets[None, :]
        dst = starts[dst_observations, None] + dst_offsets[None, :]
        counts = counts.at[
            actions[:, None, None],
            src[:, :, None],
            dst[:, None, :],
        ].add(counts_bucket)
    return counts


def _build_event_map(
    observations: np.ndarray,
    actions: np.ndarray,
    *,
    num_splits: int,
) -> _EventMap:
    validate_sequence_pair(observations, actions)
    segment_len = validate_num_splits(int(observations.shape[0]), num_splits)
    if num_splits == 1:
        transition_actions = actions[:-1]
        src_observations = observations[:-1]
        dst_observations = observations[1:]
        event_shape = (int(transition_actions.shape[0]),)
    else:
        observations_split = observations.reshape((num_splits, segment_len))
        actions_split = actions.reshape((num_splits, segment_len))
        transition_actions = actions_split[:, :-1].reshape(-1)
        src_observations = observations_split[:, :-1].reshape(-1)
        dst_observations = observations_split[:, 1:].reshape(-1)
        event_shape = (num_splits, max(segment_len - 1, 0))

    if transition_actions.size == 0:
        return _EventMap(
            event_ids=jnp.zeros(event_shape, dtype=jnp.int32),
            event_triples=jnp.zeros((0, 3), dtype=jnp.int32),
        )

    triples = np.stack([transition_actions, src_observations, dst_observations], axis=1).astype(np.int32)
    event_triples, event_ids = np.unique(triples, axis=0, return_inverse=True)
    return _EventMap(
        event_ids=jnp.asarray(event_ids.reshape(event_shape), dtype=jnp.int32),
        event_triples=jnp.asarray(event_triples, dtype=jnp.int32),
    )


def _build_event_buckets(
    event_ids: jax.Array,
    event_triples: jax.Array,
    n_clones: np.ndarray,
) -> _EventBuckets:
    event_triples_np = np.asarray(jax.device_get(event_triples), dtype=np.int32)
    event_ids_np = np.asarray(jax.device_get(event_ids), dtype=np.int32)
    if event_triples_np.shape[0] == 0:
        empty_ids = jnp.zeros_like(event_ids, dtype=jnp.int32)
        return _EventBuckets(
            transition_bucket_ids=empty_ids,
            transition_local_ids=empty_ids,
            bucket_triples=(),
            bucket_shapes=(),
        )

    src_sizes = n_clones[event_triples_np[:, 1]]
    dst_sizes = n_clones[event_triples_np[:, 2]]
    event_shapes = np.stack([src_sizes, dst_sizes], axis=1).astype(np.int32, copy=False)
    unique_shapes = np.unique(event_shapes, axis=0)
    sort_order = np.lexsort((unique_shapes[:, 1], unique_shapes[:, 0]))
    unique_shapes = unique_shapes[sort_order]

    event_bucket_ids = np.empty(event_triples_np.shape[0], dtype=np.int32)
    event_local_ids = np.empty(event_triples_np.shape[0], dtype=np.int32)
    bucket_triples: list[jax.Array] = []
    bucket_shapes: list[tuple[int, int]] = []
    for bucket_id, (src_size, dst_size) in enumerate(unique_shapes):
        event_mask = (event_shapes[:, 0] == src_size) & (event_shapes[:, 1] == dst_size)
        event_indices = np.flatnonzero(event_mask).astype(np.int32, copy=False)
        event_bucket_ids[event_indices] = bucket_id
        event_local_ids[event_indices] = np.arange(event_indices.shape[0], dtype=np.int32)
        bucket_triples.append(jnp.asarray(event_triples_np[event_indices], dtype=jnp.int32))
        bucket_shapes.append((int(src_size), int(dst_size)))

    return _EventBuckets(
        transition_bucket_ids=jnp.asarray(event_bucket_ids[event_ids_np], dtype=jnp.int32),
        transition_local_ids=jnp.asarray(event_local_ids[event_ids_np], dtype=jnp.int32),
        bucket_triples=tuple(bucket_triples),
        bucket_shapes=tuple(bucket_shapes),
    )


@jax.jit
def _split_forward_pass_masked_dense(
    T: jax.Array,
    starts: jax.Array,
    clone_mask: jax.Array,
    observations: jax.Array,
    actions: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute split EM forward probabilities using dense dynamic slices."""
    initial_mask = clone_mask[observations[:, 0]].astype(T.dtype)
    alpha_start = initial_mask / jnp.maximum(
        jnp.sum(initial_mask, axis=1, keepdims=True),
        jnp.asarray(1.0, dtype=T.dtype),
    )
    T_t_padded = _pad_transition_matrix_forward(T, int(clone_mask.shape[-1]))

    def one_segment(alpha0: jax.Array, obs_segment: jax.Array, action_segment: jax.Array):
        return _forward_pass_masked_dense_from_padded(
            T_t_padded,
            starts,
            clone_mask,
            alpha0,
            obs_segment,
            action_segment[:-1],
        )

    alpha, c_tail = jax.vmap(one_segment)(alpha_start, observations, actions)
    c0 = jnp.sum(initial_mask, axis=1) / jnp.sum(clone_mask)
    total_log_prob = jnp.sum(jnp.log(jnp.maximum(c0, jnp.finfo(T.dtype).tiny)))
    total_log_prob = total_log_prob + jnp.sum(jnp.log(jnp.maximum(c_tail, jnp.finfo(T.dtype).tiny)))
    observed_nll = -total_log_prob / observations.size
    return alpha, c_tail, observed_nll


def _split_forward_pass_masked_dense_per_device(
    T: jax.Array,
    pi: jax.Array,
    observations: jax.Array,
    actions: jax.Array,
    starts: jax.Array,
    clone_mask: jax.Array,
    max_clones: int,
    num_splits: int,
) -> tuple[jax.Array, jax.Array]:
    """Compute split EM forward probabilities on one device shard."""
    tiny = jnp.finfo(T.dtype).tiny
    observations_split = observations.reshape((num_splits, observations.shape[0] // num_splits))
    actions_split = actions.reshape((num_splits, actions.shape[0] // num_splits))
    T_t = jnp.transpose(T, (0, 2, 1))
    T_t_padded = jnp.pad(T_t, ((0, 0), (0, max_clones), (0, max_clones)))

    def one_segment(obs_segment: jax.Array, action_segment: jax.Array):
        initial_message = jax.lax.dynamic_slice(
            pi,
            (starts[obs_segment[0]],),
            (max_clones,),
        )
        initial_message = initial_message * clone_mask[obs_segment[0]]
        p_obs0 = jnp.sum(initial_message)
        initial_message = initial_message / jnp.maximum(p_obs0, tiny)

        def step(message: jax.Array, index: jax.Array):
            src_obs = obs_segment[index - 1]
            dst_obs = obs_segment[index]
            action = action_segment[index - 1]
            transition_slice = jax.lax.dynamic_slice(
                T_t_padded[action, :, :],
                (starts[dst_obs], starts[src_obs]),
                (max_clones, max_clones),
            )
            next_message = transition_slice @ message
            next_message = next_message * clone_mask[dst_obs]
            p_obs = jnp.sum(next_message)
            next_message = next_message / jnp.maximum(p_obs, tiny)
            return next_message, (next_message, p_obs)

        _, (message_tail, p_obs_tail) = jax.lax.scan(
            step,
            initial_message,
            jnp.arange(1, obs_segment.shape[0]),
        )
        messages = jnp.concatenate((initial_message[None, :], message_tail))
        p_obs = jnp.concatenate((p_obs0[None], p_obs_tail))
        return messages, p_obs

    alpha, p_obs = jax.vmap(one_segment, in_axes=(0, 0))(observations_split, actions_split)
    return p_obs.reshape(-1), alpha.reshape(-1, max_clones)


_split_forward_pass_masked_dense_per_device_pmap = jax.pmap(
    _split_forward_pass_masked_dense_per_device,
    in_axes=(0, 0, 0, 0, 0, 0, None, None),
    out_axes=(0, 0),
    static_broadcasted_argnums=(6, 7),
)


def _leading_device_sharded(x: jax.Array) -> jax.Array:
    devices = np.asarray(jax.local_devices())
    mesh = jax.sharding.Mesh(devices, ("devices",))
    sharding = jax.sharding.NamedSharding(
        mesh,
        jax.sharding.PartitionSpec("devices", *([None] * x.ndim)),
    )
    return jax.device_put(jnp.broadcast_to(x, (int(devices.shape[0]), *x.shape)), sharding)


def _leading_axis_device_sharded(x: jax.Array) -> jax.Array:
    devices = np.asarray(jax.local_devices())
    if int(x.shape[0]) != int(devices.shape[0]):
        raise ValueError(f"leading axis {x.shape[0]} does not match local device count {devices.shape[0]}.")
    mesh = jax.sharding.Mesh(devices, ("devices",))
    sharding = jax.sharding.NamedSharding(
        mesh,
        jax.sharding.PartitionSpec("devices", *([None] * (x.ndim - 1))),
    )
    return jax.device_put(x, sharding)


def _make_split_em_params(
    T: jax.Array,
    starts: jax.Array,
    clone_mask: jax.Array,
) -> _SplitEmParams:
    pi = jnp.full((T.shape[1],), 1.0 / T.shape[1], dtype=T.dtype)
    return _SplitEmParams(
        T=T,
        pi=pi,
        starts=starts,
        clone_mask=clone_mask,
        max_clones=int(clone_mask.shape[-1]),
    )


def _make_sharded_split_em_params(
    T: jax.Array,
    starts: jax.Array,
    clone_mask: jax.Array,
) -> _SplitEmParams:
    params = _make_split_em_params(T, starts, clone_mask.astype(T.dtype))
    return _SplitEmParams(
        T=_leading_device_sharded(params.T),
        pi=_leading_device_sharded(params.pi),
        starts=_leading_device_sharded(params.starts),
        clone_mask=_leading_device_sharded(params.clone_mask),
        max_clones=params.max_clones,
    )


def _reshape_sharded_forward_outputs(
    p_obs: jax.Array,
    alpha_flat: jax.Array,
    *,
    splits_per_device: int,
    segment_len: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    max_clones = int(alpha_flat.shape[-1])
    alpha = alpha_flat.reshape((alpha_flat.shape[0], splits_per_device, segment_len, max_clones))
    p_obs_split = p_obs.reshape((p_obs.shape[0], splits_per_device, segment_len))
    c_tail = p_obs_split[:, :, 1:]
    tiny = jnp.finfo(p_obs.dtype).tiny
    observed_nll_by_device = -jnp.mean(jnp.log(jnp.maximum(p_obs, tiny)), axis=1)
    return alpha, c_tail, observed_nll_by_device


def _split_expected_counts_masked_sharded(
    split_params: _SplitEmParams,
    observations_sharded: jax.Array,
    actions_sharded: jax.Array,
    event_ids_sharded: jax.Array,
    event_triples: jax.Array,
    buckets: _EventBuckets,
    *,
    em_backward_mode: EmBackwardMode = "dense_update",
) -> tuple[jax.Array, jax.Array]:
    """Compute expected counts while preserving the leading device axis."""
    n_devices, splits_per_device, segment_len = observations_sharded.shape
    observations_for_forward = observations_sharded.reshape((n_devices, splits_per_device * segment_len))
    actions_for_forward = actions_sharded.reshape((n_devices, splits_per_device * segment_len))
    p_obs, alpha_flat = _split_forward_pass_masked_dense_per_device_pmap(
        split_params.T,
        split_params.pi,
        observations_for_forward,
        actions_for_forward,
        split_params.starts,
        split_params.clone_mask,
        split_params.max_clones,
        splits_per_device,
    )
    alpha, c_tail, observed_nll_by_device = _reshape_sharded_forward_outputs(
        p_obs,
        alpha_flat,
        splits_per_device=splits_per_device,
        segment_len=segment_len,
    )
    beta_end_hat = split_params.clone_mask[
        jnp.arange(n_devices, dtype=jnp.int32)[:, None],
        observations_sharded[:, :, -1],
    ].astype(split_params.T.dtype)
    beta_end_hat = _leading_axis_device_sharded(beta_end_hat)
    if em_backward_mode == "dense_update":
        counts_by_device, _ = _backward_counts_masked_events_sum_dense_update_vmap_pmap(
            split_params.T,
            split_params.starts,
            split_params.clone_mask,
            beta_end_hat,
            observations_sharded,
            actions_sharded[:, :, :-1],
            alpha,
            c_tail,
        )
    elif em_backward_mode == "bucketed_vmap":
        counts_by_device, _ = _backward_event_counts_masked_events_sum_dense_bucketed_vmap_pmap(
            split_params.T,
            split_params.starts,
            split_params.clone_mask,
            beta_end_hat,
            observations_sharded,
            actions_sharded[:, :, :-1],
            alpha,
            c_tail,
            buckets.transition_bucket_ids,
            buckets.transition_local_ids,
            buckets.bucket_triples,
            buckets.bucket_shapes,
        )
    elif em_backward_mode == "global_scan":
        counts_by_device, _ = _backward_event_counts_masked_events_sum_dense_scan_pmap(
            split_params.T,
            split_params.starts,
            split_params.clone_mask,
            beta_end_hat,
            observations_sharded,
            actions_sharded[:, :, :-1],
            alpha,
            c_tail,
            event_ids_sharded,
            event_triples,
        )
    else:
        counts_by_device, _ = _backward_event_counts_masked_events_sum_dense_bucketed_pmap(
            split_params.T,
            split_params.starts,
            split_params.clone_mask,
            beta_end_hat,
            observations_sharded,
            actions_sharded[:, :, :-1],
            alpha,
            c_tail,
            buckets.transition_bucket_ids,
            buckets.transition_local_ids,
            buckets.bucket_triples,
            buckets.bucket_shapes,
        )
    return counts_by_device, jnp.mean(observed_nll_by_device)


@jax.jit
def _backward_event_counts_masked_events_sum_dense(
    T: jax.Array,
    starts: jax.Array,
    clone_mask: jax.Array,
    beta_end_hat: jax.Array,
    observations: jax.Array,
    actions: jax.Array,
    alpha: jax.Array,
    c_tail: jax.Array,
    event_ids: jax.Array,
    event_triples: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    max_clones = clone_mask.shape[-1]
    tiny = jnp.finfo(T.dtype).tiny
    T_padded = _pad_transition_matrix(T, max_clones)

    def one_segment(
        event_counts: jax.Array,
        inputs: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ):
        beta_segment, obs_segment, action_segment, alpha_segment, c_segment, event_segment = inputs

        def step(
            carry: tuple[jax.Array, jax.Array],
            step_inputs: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        ):
            beta_next_hat, counts_acc = carry
            event_id, a_t, x_t, x_next, alpha_t, c_t = step_inputs
            block = _dense_transition_block_padded(
                T_padded,
                starts,
                a_t,
                x_t,
                x_next,
                max_clones=max_clones,
            )
            src_mask = clone_mask[x_t].astype(T.dtype)
            dst_mask = clone_mask[x_next].astype(T.dtype)
            safe_c_t = jnp.maximum(c_t, tiny)
            weighted_beta = dst_mask * beta_next_hat
            xi_t = alpha_t[:, None] * block * weighted_beta[None, :] / safe_c_t
            beta_t_hat = (block @ weighted_beta) * src_mask / safe_c_t
            counts_acc = counts_acc.at[event_id].add(xi_t)
            return (beta_t_hat, counts_acc), None

        (beta_start, event_counts), _ = jax.lax.scan(
            step,
            (beta_segment, event_counts),
            (
                event_segment[::-1],
                action_segment[::-1],
                obs_segment[:-1][::-1],
                obs_segment[1:][::-1],
                alpha_segment[:-1][::-1],
                c_segment[::-1],
            ),
        )
        return event_counts, beta_start

    init_counts = jnp.zeros((event_triples.shape[0], max_clones, max_clones), dtype=T.dtype)
    event_counts, beta_start = jax.lax.scan(
        one_segment,
        init_counts,
        (
            beta_end_hat,
            observations,
            actions,
            alpha,
            c_tail,
            event_ids,
        ),
    )
    return _event_counts_to_dense_counts_masked(
        event_counts,
        event_triples,
        starts,
        clone_mask,
        n_actions=int(T.shape[0]),
        n_states=int(T.shape[1]),
    ), beta_start


def _backward_event_counts_masked_events_sum_dense_scan_device(
    T: jax.Array,
    starts: jax.Array,
    clone_mask: jax.Array,
    beta_end_hat: jax.Array,
    observations: jax.Array,
    actions: jax.Array,
    alpha: jax.Array,
    c_tail: jax.Array,
    event_ids: jax.Array,
    event_triples: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    counts, beta_start = _backward_event_counts_masked_events_sum_dense(
        T,
        starts,
        clone_mask,
        beta_end_hat,
        observations,
        actions,
        alpha,
        c_tail,
        event_ids,
        event_triples,
    )
    return jax.lax.psum(counts, axis_name="devices"), beta_start


@jax.jit
def _backward_counts_masked_events_sum_dense_update_vmap(
    T: jax.Array,
    starts: jax.Array,
    clone_mask: jax.Array,
    beta_end_hat: jax.Array,
    observations: jax.Array,
    actions: jax.Array,
    alpha: jax.Array,
    c_tail: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    max_clones = clone_mask.shape[-1]
    tiny = jnp.finfo(T.dtype).tiny
    T_padded = _pad_transition_matrix(T, max_clones)
    counts_init = jnp.zeros_like(T_padded)

    def one_segment(
        beta_segment: jax.Array,
        obs_segment: jax.Array,
        action_segment: jax.Array,
        alpha_segment: jax.Array,
        c_segment: jax.Array,
    ):
        def step(
            carry: tuple[jax.Array, jax.Array],
            inputs: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        ):
            counts, beta_next_hat = carry
            a_t, x_t, x_next, alpha_t, c_t = inputs
            block = _dense_transition_block_padded(
                T_padded,
                starts,
                a_t,
                x_t,
                x_next,
                max_clones=max_clones,
            )
            src_mask = clone_mask[x_t].astype(T.dtype)
            dst_mask = clone_mask[x_next].astype(T.dtype)
            safe_c_t = jnp.maximum(c_t, tiny)
            weighted_beta = dst_mask * beta_next_hat
            xi_t = alpha_t[:, None] * block * weighted_beta[None, :] / safe_c_t
            xi_t = xi_t * src_mask[:, None] * dst_mask[None, :]
            start_src = starts[x_t]
            start_dst = starts[x_next]
            count_slice = jax.lax.dynamic_slice(
                counts,
                (a_t, start_src, start_dst),
                (1, max_clones, max_clones),
            )
            counts = jax.lax.dynamic_update_slice(
                counts,
                count_slice + xi_t[None, :, :],
                (a_t, start_src, start_dst),
            )
            beta_t_hat = (block @ weighted_beta) * src_mask / safe_c_t
            return (counts, beta_t_hat), None

        (counts, beta_start), _ = jax.lax.scan(
            step,
            (counts_init, beta_segment),
            (
                action_segment[::-1],
                obs_segment[:-1][::-1],
                obs_segment[1:][::-1],
                alpha_segment[:-1][::-1],
                c_segment[::-1],
            ),
        )
        return counts[:, : T.shape[1], : T.shape[2]], beta_start

    counts_by_segment, beta_start = jax.vmap(one_segment)(
        beta_end_hat,
        observations,
        actions,
        alpha,
        c_tail,
    )
    return jnp.sum(counts_by_segment, axis=0), beta_start


def _backward_counts_masked_events_sum_dense_update_vmap_device(
    T: jax.Array,
    starts: jax.Array,
    clone_mask: jax.Array,
    beta_end_hat: jax.Array,
    observations: jax.Array,
    actions: jax.Array,
    alpha: jax.Array,
    c_tail: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    counts, beta_start = _backward_counts_masked_events_sum_dense_update_vmap(
        T,
        starts,
        clone_mask,
        beta_end_hat,
        observations,
        actions,
        alpha,
        c_tail,
    )
    return jax.lax.psum(counts, axis_name="devices"), beta_start


def _bucketed_segment_counts_scan(
    T: jax.Array,
    starts: jax.Array,
    clone_mask: jax.Array,
    beta_end_hat: jax.Array,
    observations: jax.Array,
    actions: jax.Array,
    alpha: jax.Array,
    c_tail: jax.Array,
    transition_bucket_ids: jax.Array,
    transition_local_ids: jax.Array,
    bucket_triples: tuple[jax.Array, ...],
    bucket_shapes: tuple[tuple[int, int], ...],
) -> tuple[tuple[jax.Array, ...], jax.Array]:
    """Accumulate packed per-bucket counts by scanning over segments."""
    max_clones = clone_mask.shape[-1]
    T_padded = _pad_transition_matrix(T, max_clones)
    init_counts = tuple(
        jnp.zeros((triples.shape[0], src_size, dst_size), dtype=T.dtype)
        for triples, (src_size, dst_size) in zip(bucket_triples, bucket_shapes)
    )

    def one_segment(
        bucket_counts: tuple[jax.Array, ...],
        inputs: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ):
        beta_segment, obs_segment, action_segment, alpha_segment, c_segment, bucket_segment, local_segment = inputs

        def step(
            carry: tuple[jax.Array, tuple[jax.Array, ...]],
            step_inputs: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        ):
            return _bucketed_backward_step(
                T_padded,
                starts,
                clone_mask,
                bucket_shapes=bucket_shapes,
                carry=carry,
                step_inputs=step_inputs,
            )

        (beta_start, bucket_counts), _ = jax.lax.scan(
            step,
            (beta_segment, bucket_counts),
            (
                bucket_segment[::-1],
                local_segment[::-1],
                action_segment[::-1],
                obs_segment[:-1][::-1],
                obs_segment[1:][::-1],
                alpha_segment[:-1][::-1],
                c_segment[::-1],
            ),
        )
        return bucket_counts, beta_start

    bucket_counts, beta_start = jax.lax.scan(
        one_segment,
        init_counts,
        (beta_end_hat, observations, actions, alpha, c_tail, transition_bucket_ids, transition_local_ids),
    )
    return bucket_counts, beta_start


def _bucketed_segment_counts_vmap(
    T: jax.Array,
    starts: jax.Array,
    clone_mask: jax.Array,
    beta_end_hat: jax.Array,
    observations: jax.Array,
    actions: jax.Array,
    alpha: jax.Array,
    c_tail: jax.Array,
    transition_bucket_ids: jax.Array,
    transition_local_ids: jax.Array,
    bucket_triples: tuple[jax.Array, ...],
    bucket_shapes: tuple[tuple[int, int], ...],
) -> tuple[tuple[jax.Array, ...], jax.Array]:
    """Like ``_bucketed_segment_counts_scan`` but vmaps segments and sums them."""
    max_clones = clone_mask.shape[-1]
    T_padded = _pad_transition_matrix(T, max_clones)
    init_counts = tuple(
        jnp.zeros((triples.shape[0], src_size, dst_size), dtype=T.dtype)
        for triples, (src_size, dst_size) in zip(bucket_triples, bucket_shapes)
    )

    def one_segment(
        beta_segment: jax.Array,
        obs_segment: jax.Array,
        action_segment: jax.Array,
        alpha_segment: jax.Array,
        c_segment: jax.Array,
        bucket_segment: jax.Array,
        local_segment: jax.Array,
    ):
        def step(
            carry: tuple[jax.Array, tuple[jax.Array, ...]],
            step_inputs: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        ):
            return _bucketed_backward_step(
                T_padded,
                starts,
                clone_mask,
                bucket_shapes=bucket_shapes,
                carry=carry,
                step_inputs=step_inputs,
            )

        (beta_start, bucket_counts), _ = jax.lax.scan(
            step,
            (beta_segment, init_counts),
            (
                bucket_segment[::-1],
                local_segment[::-1],
                action_segment[::-1],
                obs_segment[:-1][::-1],
                obs_segment[1:][::-1],
                alpha_segment[:-1][::-1],
                c_segment[::-1],
            ),
        )
        return bucket_counts, beta_start

    bucket_counts_by_segment, beta_start = jax.vmap(one_segment)(
        beta_end_hat,
        observations,
        actions,
        alpha,
        c_tail,
        transition_bucket_ids,
        transition_local_ids,
    )
    bucket_counts = tuple(jnp.sum(counts_bucket, axis=0) for counts_bucket in bucket_counts_by_segment)
    return bucket_counts, beta_start


def _densify_bucket_counts(
    bucket_counts: tuple[jax.Array, ...],
    bucket_triples: tuple[jax.Array, ...],
    starts: jax.Array,
    beta_start: jax.Array,
    *,
    bucket_shapes: tuple[tuple[int, int], ...],
    n_actions: int,
    n_states: int,
) -> tuple[jax.Array, jax.Array]:
    return _bucket_counts_to_dense_counts(
        bucket_counts,
        bucket_triples,
        starts,
        bucket_shapes=bucket_shapes,
        n_actions=n_actions,
        n_states=n_states,
    ), beta_start


@partial(jax.jit, static_argnames=("bucket_shapes",))
def _backward_event_counts_masked_events_sum_dense_bucketed(
    T: jax.Array,
    starts: jax.Array,
    clone_mask: jax.Array,
    beta_end_hat: jax.Array,
    observations: jax.Array,
    actions: jax.Array,
    alpha: jax.Array,
    c_tail: jax.Array,
    transition_bucket_ids: jax.Array,
    transition_local_ids: jax.Array,
    bucket_triples: tuple[jax.Array, ...],
    *,
    bucket_shapes: tuple[tuple[int, int], ...],
) -> tuple[jax.Array, jax.Array]:
    bucket_counts, beta_start = _bucketed_segment_counts_scan(
        T,
        starts,
        clone_mask,
        beta_end_hat,
        observations,
        actions,
        alpha,
        c_tail,
        transition_bucket_ids,
        transition_local_ids,
        bucket_triples,
        bucket_shapes,
    )
    return _densify_bucket_counts(
        bucket_counts,
        bucket_triples,
        starts,
        beta_start,
        bucket_shapes=bucket_shapes,
        n_actions=int(T.shape[0]),
        n_states=int(T.shape[1]),
    )


def _backward_event_counts_masked_events_sum_dense_bucketed_device(
    T: jax.Array,
    starts: jax.Array,
    clone_mask: jax.Array,
    beta_end_hat: jax.Array,
    observations: jax.Array,
    actions: jax.Array,
    alpha: jax.Array,
    c_tail: jax.Array,
    transition_bucket_ids: jax.Array,
    transition_local_ids: jax.Array,
    bucket_triples: tuple[jax.Array, ...],
    bucket_shapes: tuple[tuple[int, int], ...],
) -> tuple[jax.Array, jax.Array]:
    bucket_counts, beta_start = _bucketed_segment_counts_scan(
        T,
        starts,
        clone_mask,
        beta_end_hat,
        observations,
        actions,
        alpha,
        c_tail,
        transition_bucket_ids,
        transition_local_ids,
        bucket_triples,
        bucket_shapes,
    )
    bucket_counts = jax.lax.psum(bucket_counts, axis_name="devices")
    return _densify_bucket_counts(
        bucket_counts,
        bucket_triples,
        starts,
        beta_start,
        bucket_shapes=bucket_shapes,
        n_actions=int(T.shape[0]),
        n_states=int(T.shape[1]),
    )


@partial(jax.jit, static_argnames=("bucket_shapes",))
def _backward_event_counts_masked_events_sum_dense_bucketed_vmap(
    T: jax.Array,
    starts: jax.Array,
    clone_mask: jax.Array,
    beta_end_hat: jax.Array,
    observations: jax.Array,
    actions: jax.Array,
    alpha: jax.Array,
    c_tail: jax.Array,
    transition_bucket_ids: jax.Array,
    transition_local_ids: jax.Array,
    bucket_triples: tuple[jax.Array, ...],
    *,
    bucket_shapes: tuple[tuple[int, int], ...],
) -> tuple[jax.Array, jax.Array]:
    bucket_counts, beta_start = _bucketed_segment_counts_vmap(
        T,
        starts,
        clone_mask,
        beta_end_hat,
        observations,
        actions,
        alpha,
        c_tail,
        transition_bucket_ids,
        transition_local_ids,
        bucket_triples,
        bucket_shapes,
    )
    return _densify_bucket_counts(
        bucket_counts,
        bucket_triples,
        starts,
        beta_start,
        bucket_shapes=bucket_shapes,
        n_actions=int(T.shape[0]),
        n_states=int(T.shape[1]),
    )


def _backward_event_counts_masked_events_sum_dense_bucketed_vmap_device(
    T: jax.Array,
    starts: jax.Array,
    clone_mask: jax.Array,
    beta_end_hat: jax.Array,
    observations: jax.Array,
    actions: jax.Array,
    alpha: jax.Array,
    c_tail: jax.Array,
    transition_bucket_ids: jax.Array,
    transition_local_ids: jax.Array,
    bucket_triples: tuple[jax.Array, ...],
    bucket_shapes: tuple[tuple[int, int], ...],
) -> tuple[jax.Array, jax.Array]:
    bucket_counts, beta_start = _bucketed_segment_counts_vmap(
        T,
        starts,
        clone_mask,
        beta_end_hat,
        observations,
        actions,
        alpha,
        c_tail,
        transition_bucket_ids,
        transition_local_ids,
        bucket_triples,
        bucket_shapes,
    )
    bucket_counts = jax.lax.psum(bucket_counts, axis_name="devices")
    return _densify_bucket_counts(
        bucket_counts,
        bucket_triples,
        starts,
        beta_start,
        bucket_shapes=bucket_shapes,
        n_actions=int(T.shape[0]),
        n_states=int(T.shape[1]),
    )


_backward_event_counts_masked_events_sum_dense_bucketed_pmap = jax.pmap(
    _backward_event_counts_masked_events_sum_dense_bucketed_device,
    axis_name="devices",
    in_axes=(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, None, None),
    static_broadcasted_argnums=(11,),
)


_backward_counts_masked_events_sum_dense_update_vmap_pmap = jax.pmap(
    _backward_counts_masked_events_sum_dense_update_vmap_device,
    axis_name="devices",
    in_axes=(0, 0, 0, 0, 0, 0, 0, 0),
)


_backward_event_counts_masked_events_sum_dense_scan_pmap = jax.pmap(
    _backward_event_counts_masked_events_sum_dense_scan_device,
    axis_name="devices",
    in_axes=(0, 0, 0, 0, 0, 0, 0, 0, 0, None),
)


_backward_event_counts_masked_events_sum_dense_bucketed_vmap_pmap = jax.pmap(
    _backward_event_counts_masked_events_sum_dense_bucketed_vmap_device,
    axis_name="devices",
    in_axes=(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, None, None),
    static_broadcasted_argnums=(11,),
)


def _split_expected_counts_masked(
    T: jax.Array,
    observations: jax.Array,
    actions: jax.Array,
    *,
    num_splits: int,
    event_ids: jax.Array,
    event_triples: jax.Array,
    buckets: _EventBuckets,
    clone_mask: jax.Array,
    starts: jax.Array,
    em_backward_mode: EmBackwardMode = "dense_update",
) -> tuple[jax.Array, jax.Array]:
    """Split masked forward-backward approximation using the selected count kernel."""
    validate_sequence_pair(observations, actions)
    segment_len = validate_num_splits(int(observations.shape[0]), num_splits)
    transition_count = max(segment_len - 1, 0)
    observations_split = observations.reshape((num_splits, segment_len))
    actions_split = actions.reshape((num_splits, segment_len))

    if transition_count == 0:
        _, _, observed_nll = _split_forward_pass_masked_dense(
            T,
            starts,
            clone_mask,
            observations_split,
            actions_split,
        )
        counts = jnp.zeros_like(T)
    else:
        alpha, c_tail, observed_nll = _split_forward_pass_masked_dense(
            T,
            starts,
            clone_mask,
            observations_split,
            actions_split,
        )
        if em_backward_mode == "dense_update":
            counts, _ = _backward_counts_masked_events_sum_dense_update_vmap(
                T,
                starts,
                clone_mask,
                clone_mask[observations_split[:, -1]].astype(T.dtype),
                observations_split,
                actions_split[:, :-1],
                alpha,
                c_tail,
            )
        elif em_backward_mode == "bucketed_vmap":
            counts, _ = _backward_event_counts_masked_events_sum_dense_bucketed_vmap(
                T,
                starts,
                clone_mask,
                clone_mask[observations_split[:, -1]].astype(T.dtype),
                observations_split,
                actions_split[:, :-1],
                alpha,
                c_tail,
                buckets.transition_bucket_ids,
                buckets.transition_local_ids,
                buckets.bucket_triples,
                bucket_shapes=buckets.bucket_shapes,
            )
        elif em_backward_mode == "global_scan":
            event_ids_split = event_ids.reshape((num_splits, transition_count))
            counts, _ = _backward_event_counts_masked_events_sum_dense(
                T,
                starts,
                clone_mask,
                clone_mask[observations_split[:, -1]].astype(T.dtype),
                observations_split,
                actions_split[:, :-1],
                alpha,
                c_tail,
                event_ids_split,
                event_triples,
            )
        else:
            counts, _ = _backward_event_counts_masked_events_sum_dense_bucketed(
                T,
                starts,
                clone_mask,
                clone_mask[observations_split[:, -1]].astype(T.dtype),
                observations_split,
                actions_split[:, :-1],
                alpha,
                c_tail,
                buckets.transition_bucket_ids,
                buckets.transition_local_ids,
                buckets.bucket_triples,
                bucket_shapes=buckets.bucket_shapes,
            )
    return counts, observed_nll


def _split_soft_expected_counts_from_splits(
    T: jax.Array,
    state_likelihoods_split: jax.Array,
    actions_split: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Split forward-backward for 2-D soft evidence."""
    n_actions = T.shape[0]
    n_states = T.shape[1]
    tiny = jnp.finfo(T.dtype).tiny
    pi = jnp.full((n_states,), 1.0 / n_states, dtype=T.dtype)

    def one_segment(
        liks: jax.Array,
        actions: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        init_raw = pi * liks[0]
        p0 = jnp.sum(init_raw)
        alpha0 = init_raw / jnp.maximum(p0, tiny)

        def forward_step(alpha_t: jax.Array, inputs: tuple[jax.Array, jax.Array]):
            action_t, lik_next = inputs
            pred = alpha_t @ T[action_t]
            raw = pred * lik_next
            p_t = jnp.sum(raw)
            alpha_next = raw / jnp.maximum(p_t, tiny)
            return alpha_next, (alpha_next, p_t)

        _, (alpha_tail, p_tail) = jax.lax.scan(
            forward_step,
            alpha0,
            (actions[:-1], liks[1:]),
        )
        alpha = jnp.concatenate([alpha0[None, :], alpha_tail], axis=0)
        p_obs = jnp.concatenate([p0[None], p_tail], axis=0)

        counts_init = jnp.zeros((n_actions, n_states, n_states), dtype=T.dtype)
        beta_init = jnp.full((n_states,), 1.0 / n_states, dtype=T.dtype)

        def backward_step(carry: tuple[jax.Array, jax.Array], i: jax.Array):
            counts, beta_next = carry
            action_t = actions[i]
            weighted_beta = beta_next * liks[i + 1]
            xi = alpha[i, :, None] * T[action_t] * weighted_beta[None, :]
            xi = xi / jnp.maximum(jnp.sum(xi), tiny)
            beta_t = T[action_t] @ weighted_beta
            beta_t = beta_t / jnp.maximum(jnp.sum(beta_t), tiny)
            return (counts.at[action_t].add(xi), beta_t), None

        inner_len = liks.shape[0] - 1
        (counts, _), _ = jax.lax.scan(
            backward_step,
            (counts_init, beta_init),
            jnp.arange(inner_len - 1, -1, -1),
        )
        soft_obs_nll = -jnp.sum(jnp.log(jnp.maximum(p_obs, tiny))) / liks.shape[0]
        return counts, soft_obs_nll

    counts_by_segment, soft_obs_nll_by_segment = jax.vmap(one_segment)(state_likelihoods_split, actions_split)
    return (
        jnp.sum(counts_by_segment, axis=0),
        jnp.mean(soft_obs_nll_by_segment),
    )


_split_soft_expected_counts_from_splits_jit = jax.jit(_split_soft_expected_counts_from_splits)


def _split_soft_expected_counts_device(
    T: jax.Array,
    state_likelihoods_split: jax.Array,
    actions_split: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    counts, soft_obs_nll = _split_soft_expected_counts_from_splits(
        T,
        state_likelihoods_split,
        actions_split,
    )
    counts = jax.lax.psum(counts, axis_name="devices")
    soft_obs_nll = jax.lax.pmean(soft_obs_nll, axis_name="devices")
    return counts, soft_obs_nll


_split_soft_expected_counts_pmap = jax.pmap(
    _split_soft_expected_counts_device,
    in_axes=(0, 0, 0),
    out_axes=(0, 0),
    axis_name="devices",
)


def _split_soft_expected_counts(
    T: jax.Array,
    state_likelihoods: jax.Array,
    actions: jax.Array,
    *,
    num_splits: int,
) -> tuple[jax.Array, jax.Array]:
    """Single-device split soft E-step (segments vmapped on one device)."""
    segment_len = validate_num_splits(int(state_likelihoods.shape[0]), num_splits)
    state_likelihoods_split = state_likelihoods.reshape((num_splits, segment_len, state_likelihoods.shape[1]))
    actions_split = actions.reshape((num_splits, segment_len))
    return _split_soft_expected_counts_from_splits_jit(
        T,
        state_likelihoods_split,
        actions_split,
    )


@jax.jit
def _viterbi_forward_pass_dense(
    T: jax.Array,
    starts: jax.Array,
    clone_mask: jax.Array,
    observations: jax.Array,
    actions: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Viterbi forward pass without obs-pair block materialization."""
    max_clones = clone_mask.shape[-1]
    T_t_padded = _pad_transition_matrix_forward(T, max_clones)
    delta, bps_steps, _ = _viterbi_forward_pass_dense_from_padded(
        T_t_padded,
        starts,
        clone_mask,
        observations,
        actions,
    )
    return delta, bps_steps


def _viterbi_forward_dense_segments_impl(
    T: jax.Array,
    starts: jax.Array,
    clone_mask: jax.Array,
    observations: jax.Array,
    actions: jax.Array,
) -> jax.Array:
    """Score independent split Viterbi segments using one padded T per call."""
    max_clones = clone_mask.shape[-1]
    T_t_padded = _pad_transition_matrix_forward(T, max_clones)

    def one_segment(obs_segment: jax.Array, action_segment: jax.Array) -> jax.Array:
        _, bps_steps, _ = _viterbi_forward_pass_dense_from_padded(
            T_t_padded,
            starts,
            clone_mask,
            obs_segment,
            action_segment,
        )
        return bps_steps

    return jax.vmap(one_segment)(observations, actions)


_viterbi_forward_dense_segments = jax.jit(_viterbi_forward_dense_segments_impl)
_viterbi_forward_dense_segments_pmap = jax.pmap(
    _viterbi_forward_dense_segments_impl,
    in_axes=(None, None, None, 0, 0),
)


def _soft_viterbi_forward_bps(
    T: jax.Array,
    evidence: jax.Array,
    state_emissions: jax.Array,
    actions: jax.Array,
) -> jax.Array:
    _, bps_steps, _ = _soft_viterbi_forward_pass(T, evidence, state_emissions, actions)
    return bps_steps


_soft_viterbi_forward_segments = jax.jit(
    lambda T, evidence, state_emissions, actions: jax.vmap(_soft_viterbi_forward_bps, in_axes=(None, 0, None, 0))(
        T, evidence, state_emissions, actions
    )
)
_soft_viterbi_forward_segments_pmap = jax.pmap(
    lambda T, evidence, state_emissions, actions: jax.vmap(_soft_viterbi_forward_bps, in_axes=(None, 0, None, 0))(
        T, evidence, state_emissions, actions
    ),
    in_axes=(None, 0, None, 0),
)


def _soft_viterbi_forward_bps_arrays(
    T: jax.Array,
    evidence: jax.Array,
    state_emissions: jax.Array,
    actions: jax.Array,
    *,
    num_splits: int = 1,
) -> jax.Array:
    segment_len = validate_num_splits(int(evidence.shape[0]), num_splits)
    if num_splits == 1:
        return _soft_viterbi_forward_bps(T, evidence, state_emissions, actions)

    n_obs = evidence.shape[1]
    evidence_split = evidence.reshape((num_splits, segment_len, n_obs))
    actions_split = actions.reshape((num_splits, segment_len))
    layout = _segment_device_layout(num_splits)
    if layout is not None:
        n_devices, splits_per_device = layout
        bps_steps = _soft_viterbi_forward_segments_pmap(
            T,
            evidence_split.reshape((n_devices, splits_per_device, segment_len, n_obs)),
            state_emissions,
            actions_split.reshape((n_devices, splits_per_device, segment_len)),
        )
        return bps_steps.reshape(-1)

    return _soft_viterbi_forward_segments(T, evidence_split, state_emissions, actions_split).reshape(-1)


def eval_viterbi_path_bps(
    T: jax.Array,
    observations: np.ndarray | jax.Array,
    actions: np.ndarray | jax.Array,
    *,
    n_clones: int | Sequence[int] | np.ndarray,
    num_splits: int = 1,
) -> np.ndarray:
    """Evaluate Viterbi path costs in bits for each observation step."""
    T = jnp.asarray(T)
    if T.ndim != 3 or T.shape[1] != T.shape[2]:
        raise ValueError("T must have shape (n_actions, n_states, n_states).")
    n_actions = int(T.shape[0])
    n_states = int(T.shape[1])
    n_clones_np = clone_counts_for_state_count(n_clones, n_states)
    n_obs = int(n_clones_np.shape[0])

    validate_sequence_pair(observations, actions)
    if is_soft_evidence(observations):
        evidence, _ = validate_soft_evidence(
            observations,
            name="observations",
            n_observations=n_obs,
        )
        act_seq, _ = validate_ids(actions, name="actions", max_allowed=n_actions)
        if evidence.shape[0] == 0:
            raise ValueError("observations and actions must be nonempty.")
        state_emissions = jnp.asarray(state_emission_ids(n_clones_np), dtype=jnp.int32)
        bps_steps = _soft_viterbi_forward_bps_arrays(
            T,
            evidence.astype(T.dtype),
            state_emissions,
            act_seq,
            num_splits=int(num_splits),
        )
        return np.asarray(bps_steps, dtype=np.float32)

    obs_seq, _ = validate_ids(observations, name="observations", max_allowed=n_obs)
    act_seq, _ = validate_ids(actions, name="actions", max_allowed=n_actions)
    if obs_seq.shape[0] == 0:
        raise ValueError("observations and actions must be nonempty.")
    resolved_num_splits = int(num_splits)
    segment_len = validate_num_splits(int(obs_seq.shape[0]), resolved_num_splits)

    starts = jnp.asarray(clone_starts(n_clones_np), dtype=jnp.int32)
    clone_mask_arr = jnp.asarray(clone_mask(n_clones_np))

    if resolved_num_splits == 1:
        _, bps_steps = _viterbi_forward_pass_dense(T, starts, clone_mask_arr, obs_seq, act_seq)
        return np.asarray(bps_steps, dtype=np.float32)

    observations_split = obs_seq.reshape((resolved_num_splits, segment_len))
    actions_split = act_seq.reshape((resolved_num_splits, segment_len))
    layout = _segment_device_layout(resolved_num_splits)
    if layout is not None:
        n_devices, splits_per_device = layout
        bps_steps = _viterbi_forward_dense_segments_pmap(
            T,
            starts,
            clone_mask_arr,
            observations_split.reshape((n_devices, splits_per_device, segment_len)),
            actions_split.reshape((n_devices, splits_per_device, segment_len)),
        )
    else:
        bps_steps = _viterbi_forward_dense_segments(
            T,
            starts,
            clone_mask_arr,
            observations_split,
            actions_split,
        )
    return np.asarray(bps_steps.reshape(-1), dtype=np.float32)


@partial(jax.jit, static_argnames=("n_actions", "n_states", "dtype"))
def _state_transition_counts(
    states: jax.Array,
    actions: jax.Array,
    n_actions: int,
    n_states: int,
    dtype: jnp.dtype,
) -> jax.Array:
    """Count action-conditioned transitions in a hard latent state sequence."""
    transition_actions = actions[: states.shape[0] - 1]
    flat_ids = transition_actions * (n_states * n_states) + states[:-1] * n_states + states[1:]
    flat_counts = jnp.bincount(flat_ids, length=n_actions * n_states * n_states)
    return flat_counts.astype(dtype).reshape((n_actions, n_states, n_states))


def _state_transition_counts_split_impl(
    states: jax.Array,
    actions: jax.Array,
    n_actions: int,
    n_states: int,
    dtype: jnp.dtype,
) -> jax.Array:
    """Count hard transitions inside each split segment, dropping boundaries."""
    transition_actions = actions[:, :-1]
    flat_ids = transition_actions * (n_states * n_states) + states[:, :-1] * n_states + states[:, 1:]
    flat_counts = jnp.bincount(
        flat_ids.reshape(-1),
        length=n_actions * n_states * n_states,
    )
    return flat_counts.astype(dtype).reshape((n_actions, n_states, n_states))


_state_transition_counts_split = jax.jit(
    _state_transition_counts_split_impl,
    static_argnames=("n_actions", "n_states", "dtype"),
)


def _state_transition_counts_split_device(
    states: jax.Array,
    actions: jax.Array,
    n_actions: int,
    n_states: int,
    dtype: jnp.dtype,
) -> jax.Array:
    counts = _state_transition_counts_split_impl(states, actions, n_actions, n_states, dtype)
    return jax.lax.psum(counts, axis_name="devices")


_state_transition_counts_split_pmap = jax.pmap(
    _state_transition_counts_split_device,
    axis_name="devices",
    in_axes=(0, 0, None, None, None),
    static_broadcasted_argnums=(2, 3, 4),
)


@jax.jit
def _transition_prior_log_score(T: jax.Array, learn_prior: jax.Array) -> jax.Array:
    """Transition-prior contribution shared by EM and Viterbi scores."""
    tiny = jnp.finfo(T.dtype).tiny
    log_T = jnp.where(learn_prior > 0, jnp.log(jnp.maximum(T, tiny)), jnp.asarray(0.0, dtype=T.dtype))
    return jnp.sum(learn_prior * log_T)


@partial(jax.jit, static_argnames=("include_prior",))
def _regularized_viterbi_score(
    T: jax.Array,
    path_log_score: jax.Array,
    learn_prior: jax.Array,
    *,
    include_prior: bool,
) -> jax.Array:
    """Viterbi objective: hard max-path log score plus the transition-prior log term (when included)."""
    score = path_log_score.astype(T.dtype)
    if include_prior:
        return score + _transition_prior_log_score(T, learn_prior)
    return score


@jax.jit
def _regularized_observed_em_score(
    T: jax.Array,
    observed_nll: jax.Array,
    n_steps: jax.Array,
    learn_prior: jax.Array,
) -> jax.Array:
    """Normalized EM objective: mean log-likelihood plus mean transition-prior log score."""
    normalizer = n_steps.astype(T.dtype)
    log_likelihood = -observed_nll
    return log_likelihood + _transition_prior_log_score(T, learn_prior) / normalizer


@dataclass(frozen=True)
class _StepOutputs:
    """One E-step (EM) or decode (Viterbi) under the current model state."""

    counts: jax.Array
    plain_counts: jax.Array
    plain_T: jax.Array
    metric_value: jax.Array
    score_value: jax.Array
    states: jax.Array | None
    new_key: jax.Array | None


@dataclass(frozen=True)
class _FitInputs:
    """Validated, model-independent inputs shared by EM and Viterbi fits."""

    is_soft: bool
    train_actions_jax: jax.Array
    train_observations_jax: jax.Array | None
    train_observations_np: np.ndarray | None
    train_actions_np: np.ndarray
    state_likelihoods: jax.Array | None
    eval_observations_jax: jax.Array | None
    eval_actions_jax: jax.Array | None
    n_actions: int
    n_clones_np: np.ndarray
    n_states: int
    transition_support_jax: jax.Array
    learn_prior: jax.Array
    T0: jax.Array
    score_n_steps: jax.Array
    num_splits: int


def _prepare_fit_inputs(
    train_observations: Any,
    train_actions: Any,
    eval_observations: Any,
    eval_actions: Any,
    *,
    is_soft: bool,
    n_observations: int | None,
    n_actions: int | None,
    config: CscgEmConfig | CscgViterbiConfig,
    initial_T: Any,
    transition_support_override: Any = None,
) -> _FitInputs:
    """Shared validation/setup for both algorithms and both evidence modes."""
    validate_sequence_pair(
        train_observations,
        train_actions,
        observations_name="train_observations",
        actions_name="train_actions",
    )
    if is_soft:
        train_obs_jax, train_n_obs = validate_soft_evidence(
            train_observations,
            name="train_observations",
            n_observations=None if n_observations is None else int(n_observations),
        )
    else:
        train_obs_jax, train_n_obs = validate_ids(train_observations, name="train_observations")
    train_actions_jax, train_n_actions = validate_ids(train_actions, name="train_actions")
    if train_obs_jax.shape[0] == 0:
        raise ValueError("train_observations and train_actions must be nonempty.")
    num_splits = int(config.num_splits)
    if num_splits > 1:
        validate_num_splits(int(train_obs_jax.shape[0]), num_splits)

    eval_obs_jax: jax.Array | None = None
    eval_actions_jax: jax.Array | None = None
    eval_n_obs = 0
    eval_n_actions = 0
    if (eval_observations is None) != (eval_actions is None):
        raise ValueError("eval_observations and eval_actions must be provided together.")
    if eval_observations is not None and eval_actions is not None:
        validate_sequence_pair(
            eval_observations,
            eval_actions,
            observations_name="eval_observations",
            actions_name="eval_actions",
        )
        if is_soft:
            eval_obs_jax, eval_n_obs = validate_soft_evidence(
                eval_observations,
                name="eval_observations",
                n_observations=train_n_obs,
            )
        else:
            eval_obs_jax, eval_n_obs = validate_ids(eval_observations, name="eval_observations")
        eval_actions_jax, eval_n_actions = validate_ids(eval_actions, name="eval_actions")
        if eval_obs_jax.shape[0] == 0:
            raise ValueError("eval_observations and eval_actions must be nonempty.")
        if num_splits > 1:
            validate_num_splits(int(eval_obs_jax.shape[0]), num_splits)

    min_n_actions = max(train_n_actions, eval_n_actions)
    min_n_obs = max(train_n_obs, eval_n_obs)
    if n_actions is not None and n_actions < min_n_actions:
        raise ValueError(f"n_actions={n_actions} does not cover action ids 0..{min_n_actions - 1}.")
    if is_soft:
        if n_observations is not None and n_observations != min_n_obs:
            raise ValueError(f"n_observations={n_observations} does not match soft evidence width {min_n_obs}.")
        n_obs = min_n_obs
    else:
        if n_observations is not None and n_observations < min_n_obs:
            raise ValueError(f"n_observations={n_observations} does not cover observation ids 0..{min_n_obs - 1}.")
        n_obs = min_n_obs if n_observations is None else int(n_observations)
    resolved_n_actions = min_n_actions if n_actions is None else int(n_actions)
    n_clones_np = normalize_n_clones(config.n_clones, n_obs)
    n_states = int(n_clones_np.sum())

    train_actions_np = np.asarray(train_actions_jax)
    train_observations_np: np.ndarray | None = None
    if transition_support_override is not None:
        transition_support_np = np.asarray(transition_support_override, dtype=bool)
        expected_support_shape = (resolved_n_actions, n_states, n_states)
        if transition_support_np.shape != expected_support_shape:
            raise ValueError(
                f"transition_support has shape {transition_support_np.shape}, expected {expected_support_shape}."
            )
        if not transition_support_np.any(axis=-1).all():
            raise ValueError("transition_support must allow at least one destination in every row.")
    elif is_soft:
        transition_support_np = build_transition_support_soft_evidence(
            sparse_transition_support=config.sparse_transition_support,
            evidence=np.asarray(train_obs_jax, dtype=np.float32),
            actions=train_actions_np,
            n_actions=resolved_n_actions,
            n_clones=n_clones_np,
            active_threshold=config.soft_active_threshold,
        )
    else:
        train_observations_np = np.asarray(train_obs_jax)
        transition_support_np = build_transition_support(
            sparse_transition_support=config.sparse_transition_support,
            observations=train_observations_np,
            actions=train_actions_np,
            n_actions=resolved_n_actions,
            n_clones=n_clones_np,
        )

    learn_prior_np = make_train_prior(transition_support=transition_support_np, tau=config.tau_train)
    if initial_T is None:
        tau_init = config.tau_init
        if tau_init <= 0.0:
            raise ValueError("config.tau_init must be strictly positive when initial_T is None.")
        init_prior_np = make_row_prior(transition_support=transition_support_np, tau=tau_init)
        initial_transition = init_from_prior(
            prior=init_prior_np,
            transition_support=transition_support_np,
            seed=config.seed,
        )
    else:
        initial_transition = np.asarray(initial_T, dtype=np.float32)
        expected_shape = (resolved_n_actions, n_states, n_states)
        if initial_transition.shape != expected_shape:
            raise ValueError(f"initial_T has shape {initial_transition.shape}, expected {expected_shape}.")
        if not np.isfinite(initial_transition).all():
            raise ValueError("initial_T must contain only finite values.")
        if np.any(initial_transition < 0.0):
            raise ValueError("initial_T must be nonnegative.")
        if not np.allclose(initial_transition.astype(np.float64).sum(axis=-1), 1.0, atol=1e-3):
            raise ValueError("initial_T rows must each sum to 1 (within atol=1e-3).")
        if transition_support_override is not None and np.any(initial_transition[~transition_support_np] != 0.0):
            raise ValueError("initial_T must be zero outside an explicit transition_support.")

    T0 = jnp.asarray(initial_transition, dtype=jnp.float32)
    state_likelihoods = (
        _state_likelihoods_from_evidence(train_obs_jax, n_clones_np).astype(T0.dtype) if is_soft else None
    )
    return _FitInputs(
        is_soft=is_soft,
        train_actions_jax=train_actions_jax,
        train_observations_jax=train_obs_jax,
        train_observations_np=train_observations_np,
        train_actions_np=train_actions_np,
        state_likelihoods=state_likelihoods,
        eval_observations_jax=eval_obs_jax,
        eval_actions_jax=eval_actions_jax,
        n_actions=resolved_n_actions,
        n_clones_np=n_clones_np,
        n_states=n_states,
        transition_support_jax=jnp.asarray(transition_support_np),
        learn_prior=jnp.asarray(learn_prior_np, dtype=jnp.float32),
        T0=T0,
        score_n_steps=jnp.asarray(int(train_obs_jax.shape[0]), dtype=jnp.float32),
        num_splits=num_splits,
    )


def _run_iterative_fit(
    *,
    inputs: _FitInputs,
    n_iter: int,
    term_early: bool,
    score_tol: float,
    iteration_offset: int,
    verbose_every: int,
    eval_every: int,
    active_state_threshold: float,
    initial_state: jax.Array,
    initial_key: jax.Array | None,
    compute_step: Callable[[jax.Array, jax.Array | None], _StepOutputs],
    m_step: Callable[[jax.Array], jax.Array],
    block_states: bool,
    make_progress: Callable[..., Any],
    make_result: Callable[..., Any],
    progress_callback: Callable[[Any], None] | None,
) -> Any:
    """Generic EM/Viterbi fit loop shared by all (algorithm, evidence)-mode drivers."""
    n_clones = inputs.n_clones_np
    num_splits = inputs.num_splits
    eval_observations_jax = inputs.eval_observations_jax
    eval_actions_jax = inputs.eval_actions_jax
    metric_history: list[float] = []
    eval_bps_history: list[float] = []
    eval_iters: list[int] = []
    final_iteration = 0
    need_score = term_early or progress_callback is not None

    def maybe_eval(plain_T: jax.Array, iteration: int, is_last: bool) -> float | None:
        if not (
            eval_observations_jax is not None
            and eval_actions_jax is not None
            and eval_every > 0
            and iteration > 0
            and (is_last or iteration % eval_every == 0)
        ):
            return None
        eval_splits = 1 if is_last else num_splits
        value = float(
            np.mean(
                eval_bps(
                    plain_T,
                    eval_observations_jax,
                    eval_actions_jax,
                    n_clones=n_clones,
                    num_splits=eval_splits,
                )
            )
        )
        eval_bps_history.append(value)
        eval_iters.append(iteration_offset + iteration)
        return value

    def report(
        iteration: int,
        step: _StepOutputs,
        iter_start: float,
        is_last: bool,
        metric: float,
        score: float | None,
        score_delta: float | None,
    ) -> None:
        eval_value = maybe_eval(step.plain_T, iteration, is_last)
        if progress_callback is None:
            return
        if not (verbose_every > 0 and (iteration == 0 or iteration % verbose_every == 0 or is_last)):
            return
        active = int(np.asarray((step.plain_counts.sum((0, 1)) > active_state_threshold).sum())) if is_last else None
        progress_callback(
            make_progress(
                iteration=iteration_offset + iteration,
                iteration_elapsed_s=perf_counter() - iter_start,
                metric=metric,
                eval_bps=eval_value,
                active_states=active,
                score=score,
                score_delta=score_delta,
            )
        )

    start = perf_counter()
    iter_start = perf_counter()
    step = compute_step(initial_state, initial_key)
    metric = float(step.metric_value)
    metric_history.append(metric)
    score = float(step.score_value) if need_score else None
    report(0, step, iter_start, n_iter == 0, metric, score, None)

    for iteration in range(1, n_iter + 1):
        iter_start = perf_counter()
        prev_score = score
        state = m_step(step.counts)
        step = compute_step(state, step.new_key)
        metric = float(step.metric_value)
        metric_history.append(metric)
        if need_score:
            score = float(step.score_value)
            score_delta = None if prev_score is None else score - prev_score
            converged = term_early and score_delta is not None and score_delta <= score_tol
        else:
            score = None
            score_delta = None
            converged = False
        final_iteration = iteration
        report(iteration, step, iter_start, iteration == n_iter or converged, metric, score, score_delta)
        if converged:
            break

    step.plain_T.block_until_ready()
    step.plain_counts.block_until_ready()
    if block_states and step.states is not None:
        step.states.block_until_ready()
    elapsed = perf_counter() - start
    active_states = int(np.asarray((step.plain_counts.sum((0, 1)) > active_state_threshold).sum()))
    if eval_observations_jax is not None and eval_actions_jax is not None and not eval_bps_history:
        eval_bps_history.append(
            float(
                np.mean(
                    eval_bps(
                        step.plain_T,
                        eval_observations_jax,
                        eval_actions_jax,
                        n_clones=n_clones,
                        num_splits=1,
                    )
                )
            )
        )
        eval_iters.append(iteration_offset + final_iteration)

    return make_result(
        plain_T=step.plain_T,
        plain_counts=step.plain_counts,
        states=step.states,
        metric_history=metric_history,
        eval_bps_history=eval_bps_history,
        eval_iters=eval_iters,
        active_states=active_states,
        elapsed=elapsed,
    )


@validate_call(config={"arbitrary_types_allowed": True})
def cscg_viterbi(
    train_observations: Any,
    train_actions: Any,
    config: CscgViterbiConfig,
    *,
    eval_observations: Any = None,
    eval_actions: Any = None,
    initial_T: Any = None,
    transition_support: Any = None,
    n_observations: IntLike | None = None,
    n_actions: IntLike | None = None,
    progress_callback: Callable[[CscgViterbiProgress], None] | None = None,
    rng_key: jax.Array | None = None,
) -> ViterbiResult:
    """Run hard-Viterbi transition updates, mirroring ``cscg_em``."""
    is_soft = is_soft_evidence(train_observations) or (
        eval_observations is not None and is_soft_evidence(eval_observations)
    )
    if eval_observations is not None and is_soft_evidence(train_observations) != is_soft_evidence(eval_observations):
        raise ValueError("train and eval observations must both be hard (1-D ids) or both soft (2-D evidence).")
    inputs = _prepare_fit_inputs(
        train_observations,
        train_actions,
        eval_observations,
        eval_actions,
        is_soft=is_soft,
        n_observations=None if n_observations is None else int(n_observations),
        n_actions=None if n_actions is None else int(n_actions),
        config=config,
        initial_T=initial_T,
        transition_support_override=transition_support,
    )

    n_clones_np = inputs.n_clones_np
    n_states = inputs.n_states
    resolved_n_actions = inputs.n_actions
    support = inputs.transition_support_jax
    learn_prior = inputs.learn_prior
    actions_jax = inputs.train_actions_jax
    dtype = inputs.T0.dtype
    num_splits = inputs.num_splits
    include_prior_in_score = config.tau_train > 0.0
    segment_len = int(actions_jax.shape[0]) // num_splits

    def count_state_transitions(states: jax.Array) -> jax.Array:
        if num_splits == 1:
            return _state_transition_counts(states, actions_jax, resolved_n_actions, n_states, dtype)
        states_split = states.reshape((num_splits, segment_len))
        segment_actions = actions_jax.reshape((num_splits, segment_len))
        layout = _segment_device_layout(num_splits)
        if layout is not None:
            n_devices, splits_per_device = layout
            counts_by_device = _state_transition_counts_split_pmap(
                states_split.reshape((n_devices, splits_per_device, segment_len)),
                segment_actions.reshape((n_devices, splits_per_device, segment_len)),
                resolved_n_actions,
                n_states,
                dtype,
            )
            return counts_by_device[0]
        return _state_transition_counts_split(states_split, segment_actions, resolved_n_actions, n_states, dtype)

    if inputs.is_soft:
        evidence = inputs.train_observations_jax
        assert evidence is not None
        state_emissions = jnp.asarray(state_emission_ids(inputs.n_clones_np), dtype=jnp.int32)

        def decode(T: jax.Array, key: jax.Array):
            key, decode_key = jax.random.split(key)
            bps_steps, states, path_log_score = _soft_viterbi_decode_arrays(
                T, evidence, state_emissions, actions_jax, decode_key, num_splits=num_splits
            )
            return bps_steps, states, path_log_score, key
    else:
        obs_jax = inputs.train_observations_jax
        assert obs_jax is not None

        def decode(T: jax.Array, key: jax.Array):
            key, decode_key = jax.random.split(key)
            bps_steps, states, path_log_score = _viterbi_decode_arrays(
                T, obs_jax, actions_jax, n_clones_np, decode_key, num_splits=num_splits
            )
            return bps_steps, states, path_log_score, key

    def compute_step(T: jax.Array, key: jax.Array | None) -> _StepOutputs:
        assert key is not None
        bps_steps, states, path_log_score, new_key = decode(T, key)
        counts = count_state_transitions(states)
        score_value = _regularized_viterbi_score(T, path_log_score, learn_prior, include_prior=include_prior_in_score)
        return _StepOutputs(
            counts=counts,
            plain_counts=counts,
            plain_T=T,
            metric_value=jnp.mean(bps_steps),
            score_value=score_value,
            states=states,
            new_key=new_key,
        )

    def m_step(counts: jax.Array) -> jax.Array:
        return posterior_mean_update(counts, support, learn_prior)

    def make_progress(*, iteration, iteration_elapsed_s, metric, eval_bps, active_states, score, score_delta):
        return CscgViterbiProgress(
            iteration=iteration,
            iteration_elapsed_s=iteration_elapsed_s,
            viterbi_path_bps=metric,
            eval_bps=eval_bps,
            active_states=active_states,
            viterbi_score=score,
            viterbi_score_delta=score_delta,
        )

    def make_result(
        *, plain_T, plain_counts, states, metric_history, eval_bps_history, eval_iters, active_states, elapsed
    ):
        return ViterbiResult(
            T=plain_T,
            counts=plain_counts,
            states=states,
            transition_support=support,
            viterbi_path_bps_history=metric_history,
            eval_bps_history=eval_bps_history,
            eval_iters=eval_iters,
            active_states=active_states,
            elapsed=elapsed,
        )

    key = jax.random.PRNGKey(config.seed) if rng_key is None else rng_key
    return _run_iterative_fit(
        inputs=inputs,
        n_iter=config.n_iter,
        term_early=config.term_early,
        score_tol=0.0,
        iteration_offset=config.iteration_offset,
        verbose_every=config.verbose_every,
        eval_every=config.eval_every,
        active_state_threshold=config.active_state_threshold,
        initial_state=inputs.T0,
        initial_key=key,
        compute_step=compute_step,
        m_step=m_step,
        block_states=True,
        make_progress=make_progress,
        make_result=make_result,
        progress_callback=progress_callback,
    )


def make_row_prior(
    *,
    transition_support: np.ndarray,
    tau: float,
) -> np.ndarray:
    """Build a Dirichlet row prior with total concentration ``tau``."""
    if tau <= 0.0:
        raise ValueError("tau must be strictly positive.")
    row_k = transition_support.sum(axis=-1, keepdims=True).astype(np.float32)
    if np.any(row_k <= 0.0):
        raise ValueError("Every transition row must have non-empty support.")
    prior = np.where(transition_support, tau / row_k, 0.0)
    return prior.astype(np.float32)


def make_train_prior(
    *,
    transition_support: np.ndarray,
    tau: float,
) -> np.ndarray:
    """Training prior, including the ``tau=0`` (unsmoothed MLE) limit."""
    if tau < 0.0:
        raise ValueError("tau must be nonnegative.")
    if tau == 0.0:
        row_k = transition_support.sum(axis=-1, keepdims=True).astype(np.float32)
        if np.any(row_k <= 0.0):
            raise ValueError("Every transition row must have non-empty support.")
        return np.zeros(transition_support.shape, dtype=np.float32)
    return make_row_prior(transition_support=transition_support, tau=tau)


def init_from_prior(
    *,
    prior: np.ndarray,
    transition_support: np.ndarray,
    seed: int,
    dtype: DTypeLike = np.float32,
) -> jax.Array:
    """Sample an initial transition matrix row-by-row from ``Dir(prior)``."""
    key = jax.random.PRNGKey(seed)
    transition_support_jax = jnp.asarray(transition_support, dtype=bool)
    prior_jax = jnp.asarray(prior, dtype=jnp.float32)
    gamma = jax.random.gamma(
        key,
        jnp.where(transition_support_jax, prior_jax, 1.0),
        dtype=jnp.float32,
    )
    weights = jnp.where(transition_support_jax, gamma, 0.0)
    row_sum = jnp.sum(weights, axis=-1, keepdims=True)
    prior_mean = _uniform_over_support(transition_support_jax, weights.dtype)
    normalized = weights / jnp.maximum(row_sum, jnp.finfo(weights.dtype).tiny)
    return jnp.asarray(jnp.where(row_sum > 0.0, normalized, prior_mean), dtype=np.dtype(dtype))


def _uniform_over_support(transition_support: jax.Array, dtype: jnp.dtype) -> jax.Array:
    """Uniform distribution over each row's support."""
    support = transition_support.astype(bool)
    row_k = jnp.sum(support, axis=-1, keepdims=True)
    row_k_safe = jnp.maximum(row_k, 1).astype(dtype)
    return jnp.where(support, jnp.asarray(1.0, dtype=dtype) / row_k_safe, jnp.asarray(0.0, dtype=dtype))


@jax.jit
def posterior_mean_update(counts: jax.Array, transition_support: jax.Array, prior: jax.Array) -> jax.Array:
    """Dirichlet posterior-mean M-step: ``T_ij = (N_ij + prior_ij) / row_sum``."""
    weights = jnp.where(transition_support, counts, 0.0) + prior
    row_sum = jnp.sum(weights, axis=-1, keepdims=True)
    fallback = _uniform_over_support(transition_support, weights.dtype)
    normalized = weights / jnp.maximum(row_sum, jnp.finfo(weights.dtype).tiny)
    return jnp.where(row_sum > 0.0, normalized, fallback)


_posterior_mean_update_pmap = jax.pmap(
    posterior_mean_update,
    in_axes=(0, 0, 0),
    out_axes=0,
)


@validate_call(config={"arbitrary_types_allowed": True})
def cscg_em(
    train_observations: Any,
    train_actions: Any,
    config: CscgEmConfig,
    *,
    eval_observations: Any = None,
    eval_actions: Any = None,
    initial_T: Any = None,
    n_observations: IntLike | None = None,
    n_actions: IntLike | None = None,
    progress_callback: Callable[[CscgEmProgress], None] | None = None,
) -> CscgEmResult:
    """EM fit for the CSCG: sample ``T`` from the Dirichlet prior, then iterate forward-backward + posterior-mean M-step ``n_iter`` times."""
    is_soft = is_soft_evidence(train_observations) or (
        eval_observations is not None and is_soft_evidence(eval_observations)
    )
    if eval_observations is not None and is_soft_evidence(train_observations) != is_soft_evidence(eval_observations):
        raise ValueError("train and eval observations must both be hard (1-D ids) or both soft (2-D evidence).")
    inputs = _prepare_fit_inputs(
        train_observations,
        train_actions,
        eval_observations,
        eval_actions,
        is_soft=is_soft,
        n_observations=None if n_observations is None else int(n_observations),
        n_actions=None if n_actions is None else int(n_actions),
        config=config,
        initial_T=initial_T,
    )

    support = inputs.transition_support_jax
    learn_prior = inputs.learn_prior
    n_clones_np = inputs.n_clones_np
    score_n_steps = inputs.score_n_steps
    actions_jax = inputs.train_actions_jax
    num_splits = inputs.num_splits
    log2 = jnp.log(2.0)

    def em_score(plain_T: jax.Array, nll: jax.Array) -> jax.Array:
        return _regularized_observed_em_score(plain_T, nll, score_n_steps, learn_prior)

    def make_progress(*, iteration, iteration_elapsed_s, metric, eval_bps, active_states, score, score_delta):
        return CscgEmProgress(
            iteration=iteration,
            iteration_elapsed_s=iteration_elapsed_s,
            train_bps=metric,
            eval_bps=eval_bps,
            active_states=active_states,
            train_score=score,
            train_score_delta=score_delta,
        )

    def make_result(
        *, plain_T, plain_counts, states, metric_history, eval_bps_history, eval_iters, active_states, elapsed
    ):
        return CscgEmResult(
            T=plain_T,
            counts=plain_counts,
            transition_support=support,
            train_bps_history=metric_history,
            eval_bps_history=eval_bps_history,
            eval_iters=eval_iters,
            active_states=active_states,
            elapsed=elapsed,
            em_backward_mode_used=config.em_backward_mode,
        )

    def plain_m_step(counts: jax.Array) -> jax.Array:
        return posterior_mean_update(counts, support, learn_prior)

    if is_soft:
        state_likelihoods = inputs.state_likelihoods
        assert state_likelihoods is not None
        layout = _segment_device_layout(num_splits)
        if layout is not None:
            n_devices, splits_per_device = layout
            segment_len = int(actions_jax.shape[0]) // num_splits
            n_states = inputs.n_states
            likelihoods_sharded = _leading_axis_device_sharded(
                state_likelihoods.reshape((n_devices, splits_per_device, segment_len, n_states))
            )
            actions_sharded = _leading_axis_device_sharded(
                actions_jax.reshape((n_devices, splits_per_device, segment_len))
            )
            transition_support_sharded = _leading_device_sharded(support)
            learn_prior_sharded = _leading_device_sharded(learn_prior)

            def compute_step_soft_sharded(T_sharded: jax.Array, _key: jax.Array | None) -> _StepOutputs:
                counts_by_device, nll_by_device = _split_soft_expected_counts_pmap(
                    T_sharded, likelihoods_sharded, actions_sharded
                )
                return _StepOutputs(
                    counts=counts_by_device,
                    plain_counts=counts_by_device[0],
                    plain_T=T_sharded[0],
                    metric_value=nll_by_device[0] / log2,
                    score_value=em_score(T_sharded[0], nll_by_device[0]),
                    states=None,
                    new_key=None,
                )

            def m_step_soft_sharded(counts_sharded: jax.Array) -> jax.Array:
                return _posterior_mean_update_pmap(counts_sharded, transition_support_sharded, learn_prior_sharded)

            compute_step = compute_step_soft_sharded
            m_step = m_step_soft_sharded
            initial_state = _leading_device_sharded(inputs.T0)
        else:

            def compute_step_soft_plain(T: jax.Array, _key: jax.Array | None) -> _StepOutputs:
                counts, nll = _split_soft_expected_counts(T, state_likelihoods, actions_jax, num_splits=num_splits)
                return _StepOutputs(
                    counts=counts,
                    plain_counts=counts,
                    plain_T=T,
                    metric_value=nll / log2,
                    score_value=em_score(T, nll),
                    states=None,
                    new_key=None,
                )

            compute_step = compute_step_soft_plain
            m_step = plain_m_step
            initial_state = inputs.T0
    else:
        obs_jax = inputs.train_observations_jax
        train_observations_np = inputs.train_observations_np
        assert obs_jax is not None and train_observations_np is not None
        clone_mask_arr = jnp.asarray(clone_mask(n_clones_np))
        starts = jnp.asarray(clone_starts(n_clones_np), dtype=jnp.int32)
        em_backward_mode = config.em_backward_mode
        segment_len = int(obs_jax.shape[0]) // num_splits
        transition_count = max(segment_len - 1, 0)
        has_events = transition_count > 0
        needs_event_map = em_backward_mode in ("global_scan", "bucketed_vmap", "bucketed_scan")
        needs_buckets = em_backward_mode in ("bucketed_vmap", "bucketed_scan")
        empty_event_ids = jnp.zeros((num_splits, transition_count), dtype=jnp.int32)
        if needs_event_map and has_events:
            event_map = _build_event_map(train_observations_np, inputs.train_actions_np, num_splits=num_splits)
            event_ids_split = event_map.event_ids.reshape((num_splits, transition_count))
        else:
            event_map = _EventMap(event_ids=empty_event_ids, event_triples=jnp.zeros((0, 3), dtype=jnp.int32))
            event_ids_split = empty_event_ids
        if needs_buckets and has_events:
            event_buckets = _build_event_buckets(event_ids_split, event_map.event_triples, n_clones_np)
        else:
            event_buckets = _EventBuckets(
                transition_bucket_ids=empty_event_ids,
                transition_local_ids=empty_event_ids,
                bucket_triples=(),
                bucket_shapes=(),
            )
        layout = _segment_device_layout(num_splits)
        use_sharded = has_events and layout is not None

        if use_sharded:
            assert layout is not None
            n_devices, splits_per_device = layout
            observations_split = obs_jax.reshape((num_splits, segment_len))
            actions_split = actions_jax.reshape((num_splits, segment_len))
            observations_sharded = _leading_axis_device_sharded(
                observations_split.reshape((n_devices, splits_per_device, segment_len))
            )
            actions_sharded = _leading_axis_device_sharded(
                actions_split.reshape((n_devices, splits_per_device, segment_len))
            )
            if needs_event_map:
                event_ids_sharded = _leading_axis_device_sharded(
                    event_ids_split.reshape((n_devices, splits_per_device, transition_count))
                )
            else:
                event_ids_sharded = empty_event_ids
            if needs_buckets:
                sharded_buckets = _EventBuckets(
                    transition_bucket_ids=_leading_axis_device_sharded(
                        event_buckets.transition_bucket_ids.reshape((n_devices, splits_per_device, transition_count))
                    ),
                    transition_local_ids=_leading_axis_device_sharded(
                        event_buckets.transition_local_ids.reshape((n_devices, splits_per_device, transition_count))
                    ),
                    bucket_triples=event_buckets.bucket_triples,
                    bucket_shapes=event_buckets.bucket_shapes,
                )
            else:
                sharded_buckets = event_buckets
            initial_split_params = _make_sharded_split_em_params(inputs.T0, starts, clone_mask_arr)
            transition_support_sharded = _leading_device_sharded(support)
            learn_prior_sharded = _leading_device_sharded(learn_prior)
            event_triples = event_map.event_triples

            def compute_step_hard_sharded(T_sharded: jax.Array, _key: jax.Array | None) -> _StepOutputs:
                params = _SplitEmParams(
                    T=T_sharded,
                    pi=initial_split_params.pi,
                    starts=initial_split_params.starts,
                    clone_mask=initial_split_params.clone_mask,
                    max_clones=initial_split_params.max_clones,
                )
                counts_by_device, nll = _split_expected_counts_masked_sharded(
                    params,
                    observations_sharded,
                    actions_sharded,
                    event_ids_sharded,
                    event_triples,
                    sharded_buckets,
                    em_backward_mode=em_backward_mode,
                )
                return _StepOutputs(
                    counts=counts_by_device,
                    plain_counts=counts_by_device[0],
                    plain_T=T_sharded[0],
                    metric_value=nll / log2,
                    score_value=em_score(T_sharded[0], nll),
                    states=None,
                    new_key=None,
                )

            def m_step_hard_sharded(counts_sharded: jax.Array) -> jax.Array:
                return _posterior_mean_update_pmap(counts_sharded, transition_support_sharded, learn_prior_sharded)

            compute_step = compute_step_hard_sharded
            m_step = m_step_hard_sharded
            initial_state = initial_split_params.T
        else:

            def compute_step_hard_plain(T: jax.Array, _key: jax.Array | None) -> _StepOutputs:
                counts, nll = _split_expected_counts_masked(
                    T,
                    obs_jax,
                    actions_jax,
                    num_splits=num_splits,
                    event_ids=event_map.event_ids,
                    event_triples=event_map.event_triples,
                    buckets=event_buckets,
                    clone_mask=clone_mask_arr,
                    starts=starts,
                    em_backward_mode=em_backward_mode,
                )
                return _StepOutputs(
                    counts=counts,
                    plain_counts=counts,
                    plain_T=T,
                    metric_value=nll / log2,
                    score_value=em_score(T, nll),
                    states=None,
                    new_key=None,
                )

            compute_step = compute_step_hard_plain
            m_step = plain_m_step
            initial_state = inputs.T0

    return _run_iterative_fit(
        inputs=inputs,
        n_iter=config.n_iter,
        term_early=config.term_early,
        score_tol=config.em_score_tol,
        iteration_offset=config.iteration_offset,
        verbose_every=config.verbose_every,
        eval_every=config.eval_every,
        active_state_threshold=config.active_state_threshold,
        initial_state=initial_state,
        initial_key=None,
        compute_step=compute_step,
        m_step=m_step,
        block_states=False,
        make_progress=make_progress,
        make_result=make_result,
        progress_callback=progress_callback,
    )
