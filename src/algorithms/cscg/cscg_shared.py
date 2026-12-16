"""Shared validation, inference and transition-support utilities for CSCGs."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Annotated, Any, cast

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import DTypeLike
from pydantic import Field, StrictBool, StrictFloat, StrictInt, validate_call
from pydantic.functional_validators import AfterValidator, BeforeValidator


def _np_to_int(v: object) -> object:
    return int(v) if isinstance(v, np.integer) else v


def _np_to_float(v: object) -> object:
    if isinstance(v, (np.integer, np.floating)):
        return float(v)
    return v


def _np_to_bool(v: object) -> object:
    return bool(v) if isinstance(v, np.bool_) else v


def _finite(v: float) -> float:
    if not math.isfinite(v):
        raise ValueError("must be a finite number")
    return v


IntLike = Annotated[StrictInt, BeforeValidator(_np_to_int)]


PositiveInt = Annotated[IntLike, Field(ge=1)]


NonNegInt = Annotated[IntLike, Field(ge=0)]


FloatLike = Annotated[
    StrictFloat | StrictInt,
    BeforeValidator(_np_to_float),
    AfterValidator(_finite),
]


NonNegFloat = Annotated[FloatLike, Field(ge=0)]


BoolLike = Annotated[StrictBool, BeforeValidator(_np_to_bool)]


def validate_ids(
    x: np.ndarray | jax.Array,
    *,
    name: str,
    max_allowed: int | None = None,
) -> tuple[jax.Array, int]:
    """Validate raw nonnegative integer ids."""
    x_np = np.asarray(x)
    if x_np.ndim != 1:
        raise ValueError(f"{name} must be a 1D integer array.")
    if x_np.size == 0:
        return jnp.empty((0,), dtype=jnp.int32), 0
    if not np.issubdtype(x_np.dtype, np.integer):
        raise ValueError(f"{name} must contain integer ids.")
    if np.any(x_np < 0):
        raise ValueError(f"{name} must contain nonnegative ids.")

    max_id = int(x_np.max())
    int32_max = int(np.iinfo(np.int32).max)
    if max_id > int32_max:
        raise ValueError(f"{name} contains ids exceeding int32 max ({int32_max}).")
    if max_allowed is not None and max_id >= max_allowed:
        raise ValueError(f"{name} contains ids outside the trained range 0..{max_allowed - 1}.")
    return jnp.asarray(x_np, dtype=jnp.int32), max_id + 1


def validate_sequence_pair(
    observations: np.ndarray | jax.Array,
    actions: np.ndarray | jax.Array,
    *,
    observations_name: str = "observations",
    actions_name: str = "actions",
) -> None:
    """Validate the hard-evidence CSCG data convention."""
    if len(observations) != len(actions):
        raise ValueError(
            f"{observations_name} and {actions_name} must have the same length; "
            "the final action's destination is unobserved."
        )


def normalize_n_clones(n_clones: int | Sequence[int] | np.ndarray, n_obs: int | None = None) -> np.ndarray:
    if isinstance(n_clones, bool):
        raise ValueError("n_clones must contain integer values.")
    if isinstance(n_clones, (list, tuple)):
        for item in n_clones:
            if isinstance(item, bool):
                raise ValueError("n_clones must contain integer values.")
    n_clones_raw = np.asarray(n_clones)
    if np.issubdtype(n_clones_raw.dtype, np.bool_):
        raise ValueError("n_clones must contain integer values.")
    if not np.issubdtype(n_clones_raw.dtype, np.integer):
        raise ValueError("n_clones must contain integer values.")
    int32_max = int(np.iinfo(np.int32).max)
    if n_clones_raw.ndim == 0:
        value = int(n_clones_raw)
        if value < 1:
            raise ValueError("n_clones must be at least 1.")
        if value > int32_max:
            raise ValueError(f"n_clones must not exceed int32 max ({int32_max}).")
        if n_obs is None:
            return np.asarray([value], dtype=np.int32)
        return np.full(n_obs, value, dtype=np.int32)

    if n_clones_raw.ndim != 1 or n_clones_raw.size == 0:
        raise ValueError("n_clones must be an int or a non-empty 1D sequence.")
    if np.any(n_clones_raw < 1):
        raise ValueError("n_clones entries must be positive.")
    if np.any(n_clones_raw > int32_max):
        raise ValueError(f"n_clones entries must not exceed int32 max ({int32_max}).")
    n_clones_np = n_clones_raw.astype(np.int32, copy=False)
    if n_obs is not None and n_clones_np.shape[0] != n_obs:
        raise ValueError(f"n_clones has length {n_clones_np.shape[0]}, expected {n_obs}.")
    return n_clones_np


def clone_counts_for_state_count(
    n_clones: int | Sequence[int] | np.ndarray,
    n_states: int,
) -> np.ndarray:
    n_clones_np = normalize_n_clones(n_clones)
    if has_equal_clones(n_clones_np) and n_clones_np.shape[0] == 1:
        n_clones_scalar = int(n_clones_np[0])
        if n_states % n_clones_scalar != 0:
            raise ValueError("T state count must be divisible by n_clones.")
        return np.full(n_states // n_clones_scalar, n_clones_scalar, dtype=np.int32)
    if int(n_clones_np.sum()) != n_states:
        raise ValueError(f"sum(n_clones)={int(n_clones_np.sum())} does not match state count {n_states}.")
    return n_clones_np


def has_equal_clones(n_clones: np.ndarray) -> bool:
    return bool(np.all(n_clones == n_clones[0]))


def clone_starts(n_clones: np.ndarray) -> np.ndarray:
    return np.hstack(([0], n_clones.cumsum())).astype(np.int32)


def clone_mask(n_clones: np.ndarray) -> np.ndarray:
    return np.arange(int(n_clones.max()), dtype=np.int32)[None, :] < n_clones[:, None]


def default_emission_matrix(
    n_clones: int | Sequence[int] | np.ndarray,
    dtype: DTypeLike = np.float32,
) -> np.ndarray:
    """Build the fixed hard-evidence emission matrix for clone observations."""
    n_clones_np = normalize_n_clones(n_clones)
    n_clones_cumsum = clone_starts(n_clones_np)
    emission = np.zeros((int(n_clones_np.sum()), int(n_clones_np.shape[0])), dtype=np.float32)
    for obs_id in range(n_clones_np.shape[0]):
        start, end = n_clones_cumsum[obs_id : obs_id + 2]
        emission[start:end, obs_id] = 1.0
    return emission.astype(dtype)


def is_soft_evidence(observations: Any) -> bool:
    ndim = getattr(observations, "ndim", None)
    if ndim is not None:
        return ndim == 2
    return np.asarray(observations).ndim == 2


def validate_soft_evidence_host(
    observations: Any,
    *,
    name: str,
    n_observations: int | None = None,
) -> tuple[np.ndarray, int]:
    """Validate + row-renormalize soft evidence, returning NUMPY (host)."""
    evidence_np = np.asarray(observations)
    if evidence_np.ndim != 2:
        raise ValueError(f"{name} must be a 2D soft-evidence array.")
    if evidence_np.shape[1] == 0:
        raise ValueError(f"{name} must have at least one observation column.")
    if not np.issubdtype(evidence_np.dtype, np.number):
        raise ValueError(f"{name} must contain numeric evidence weights.")
    evidence_np = evidence_np.astype(np.float32, copy=False)
    if not np.isfinite(evidence_np).all():
        raise ValueError(f"{name} must contain only finite evidence weights.")
    if np.any(evidence_np < 0.0):
        raise ValueError(f"{name} must contain nonnegative evidence weights.")
    row_sums = evidence_np.sum(axis=1)
    if np.any(row_sums <= 0.0):
        raise ValueError(f"every row of {name} must have positive total evidence.")
    evidence_np = evidence_np / row_sums[:, None]
    if n_observations is not None and evidence_np.shape[1] != n_observations:
        raise ValueError(f"{name} has {evidence_np.shape[1]} columns, expected n_observations={n_observations}.")
    return evidence_np, int(evidence_np.shape[1])


def validate_soft_evidence(
    observations: Any,
    *,
    name: str,
    n_observations: int | None = None,
) -> tuple[jax.Array, int]:
    evidence_np, width = validate_soft_evidence_host(observations, name=name, n_observations=n_observations)
    return jnp.asarray(evidence_np, dtype=jnp.float32), width


def state_emission_ids(n_clones: np.ndarray) -> np.ndarray:
    return np.repeat(np.arange(int(n_clones.shape[0]), dtype=np.int32), n_clones)


def _state_likelihoods_from_evidence(evidence: jax.Array, n_clones: np.ndarray) -> jax.Array:
    """Per-state soft-evidence likelihood table (len x n_states)."""
    state_emissions = jnp.asarray(state_emission_ids(n_clones), dtype=jnp.int32)
    return evidence[:, state_emissions]


def _pad_transition_matrix_forward(T: jax.Array, max_clones: int) -> jax.Array:
    """Pad transposed T for forward-layout `(dst_clone, src_clone)` slices."""
    return jnp.pad(jnp.transpose(T, (0, 2, 1)), ((0, 0), (0, max_clones), (0, max_clones)))


def _dense_transition_block_forward_padded(
    T_t_padded: jax.Array,
    starts: jax.Array,
    action: jax.Array,
    src_observation: jax.Array,
    dst_observation: jax.Array,
    *,
    max_clones: int,
) -> jax.Array:
    """Slice `(dst_clone, src_clone)` from transposed dense T padded once."""
    return jax.lax.dynamic_slice(
        T_t_padded[action, :, :],
        (starts[dst_observation], starts[src_observation]),
        (max_clones, max_clones),
    )


@jax.jit
def _forward_pass_masked_dense_from_padded(
    T_t_padded: jax.Array,
    starts: jax.Array,
    clone_mask: jax.Array,
    alpha_start: jax.Array,
    observations: jax.Array,
    actions: jax.Array,
    sequence_starts: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Run the EM forward pass on padded dense state slices."""
    max_clones = clone_mask.shape[-1]
    tiny = jnp.finfo(T_t_padded.dtype).tiny

    reset_tail = jnp.zeros(observations.shape[0] - 1, dtype=bool) if sequence_starts is None else sequence_starts[1:]

    def step(alpha_t: jax.Array, inputs: tuple[jax.Array, jax.Array, jax.Array, jax.Array]):
        a_t, x_t, x_next, reset = inputs
        dst_mask = clone_mask[x_next].astype(T_t_padded.dtype)
        block = _dense_transition_block_forward_padded(
            T_t_padded,
            starts,
            a_t,
            x_t,
            x_next,
            max_clones=max_clones,
        )
        pred = (block @ alpha_t) * dst_mask
        c_t = jnp.sum(pred)
        alpha_next = pred / jnp.maximum(c_t, tiny)
        if sequence_starts is not None:
            reset_count = jnp.sum(dst_mask)
            alpha_reset = dst_mask / jnp.maximum(reset_count, 1.0)
            alpha_next = jnp.where(reset, alpha_reset, alpha_next)
            c_t = jnp.where(reset, reset_count / jnp.sum(clone_mask), c_t)
        return alpha_next, (alpha_next, c_t)

    _, (alpha_tail, c_tail) = jax.lax.scan(
        step,
        alpha_start,
        (actions, observations[:-1], observations[1:], reset_tail),
    )
    alpha = jnp.concatenate([alpha_start[None, :], alpha_tail], axis=0)
    return alpha, c_tail


@jax.jit
def forward_pass_masked_dense(
    T: jax.Array,
    starts: jax.Array,
    clone_mask: jax.Array,
    alpha_start: jax.Array,
    observations: jax.Array,
    actions: jax.Array,
    sequence_starts: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """EM forward pass without obs-pair block materialization."""
    max_clones = clone_mask.shape[-1]
    T_t_padded = _pad_transition_matrix_forward(T, max_clones)
    return _forward_pass_masked_dense_from_padded(
        T_t_padded,
        starts,
        clone_mask,
        alpha_start,
        observations,
        actions,
        sequence_starts,
    )


def validate_num_splits(sequence_length: int, num_splits: int) -> int:
    if num_splits < 1:
        raise ValueError("num_splits must be at least 1.")
    if sequence_length % num_splits != 0:
        raise ValueError(f"len(observations)={sequence_length} must be divisible by num_splits={num_splits}.")
    return sequence_length // num_splits


def validate_sequence_starts(
    sequence_starts: np.ndarray | jax.Array | None,
    sequence_length: int,
) -> jax.Array | None:
    if sequence_starts is None:
        return None
    starts = np.asarray(sequence_starts)
    if starts.dtype != np.bool_ or starts.shape != (sequence_length,):
        raise ValueError(f"sequence_starts must be a boolean array with shape {(sequence_length,)}.")
    return jnp.asarray(starts)


def _segment_device_layout(num_splits: int) -> tuple[int, int] | None:
    """Decide whether ``num_splits`` segments shard across local devices."""
    n_devices = jax.local_device_count()
    if n_devices > 1 and num_splits % n_devices == 0:
        return n_devices, num_splits // n_devices
    return None


@jax.jit
def _viterbi_forward_pass_dense_from_padded(
    T_t_padded: jax.Array,
    starts: jax.Array,
    clone_mask: jax.Array,
    observations: jax.Array,
    actions: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Viterbi forward pass plus the natural-log max-path score."""
    max_clones = clone_mask.shape[-1]
    tiny = jnp.finfo(T_t_padded.dtype).tiny
    transition_actions = actions[:-1]
    init_mask = clone_mask[observations[0]].astype(T_t_padded.dtype)
    init_delta_raw = init_mask / jnp.sum(clone_mask)
    init_scale = jnp.max(init_delta_raw)
    init_delta = init_delta_raw / jnp.maximum(init_scale, tiny)

    def step(
        delta_t: jax.Array,
        inputs: tuple[jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
        a_t, x_t, x_next = inputs
        dst_mask = clone_mask[x_next].astype(T_t_padded.dtype)
        block = _dense_transition_block_forward_padded(
            T_t_padded,
            starts,
            a_t,
            x_t,
            x_next,
            max_clones=max_clones,
        )
        scores = block * delta_t[None, :]
        delta_next_raw = jnp.max(scores, axis=1) * dst_mask
        scale_t = jnp.maximum(jnp.max(delta_next_raw), tiny)
        delta_next = delta_next_raw / scale_t
        return delta_next, (delta_next, scale_t)

    _, (delta_tail, scale_tail) = jax.lax.scan(
        step,
        init_delta,
        (transition_actions, observations[:-1], observations[1:]),
    )

    delta = jnp.concatenate([init_delta[None, :], delta_tail], axis=0)
    last_score = jnp.max(delta[-1])
    scales = jnp.concatenate([init_scale[None], scale_tail], axis=0)
    log_steps = jnp.log(jnp.maximum(scales, tiny))
    log_steps = log_steps.at[-1].add(jnp.log(jnp.maximum(last_score, tiny)))
    path_log_score = jnp.sum(log_steps)
    bps_steps = -log_steps / jnp.log(2.0)
    return delta, bps_steps, path_log_score


def _viterbi_pass_dense_from_padded(
    T_t_padded: jax.Array,
    starts: jax.Array,
    clone_mask: jax.Array,
    observations: jax.Array,
    actions: jax.Array,
    rng_key: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Viterbi decoding from a pre-padded transposed dense transition matrix."""
    max_clones = clone_mask.shape[-1]
    transition_actions = actions[:-1]
    delta, bps_steps, path_log_score = _viterbi_forward_pass_dense_from_padded(
        T_t_padded,
        starts,
        clone_mask,
        observations,
        actions,
    )
    last_key, trace_key = jax.random.split(rng_key)
    last_clone = _random_argmax(delta[-1], clone_mask[observations[-1]], last_key)

    def traceback_step(
        carry: tuple[jax.Array, jax.Array],
        inputs: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
        clone_next, key = carry
        delta_t, a_t, x_t, x_next = inputs
        block = _dense_transition_block_forward_padded(
            T_t_padded,
            starts,
            a_t,
            x_t,
            x_next,
            max_clones=max_clones,
        )
        scores = delta_t * block[clone_next, :]
        step_key, next_key = jax.random.split(key)
        clone_t = _random_argmax(scores, clone_mask[x_t], step_key)
        return (clone_t, next_key), clone_t

    (_, _), clones = jax.lax.scan(
        traceback_step,
        (last_clone, trace_key),
        (delta[:-1], transition_actions, observations[:-1], observations[1:]),
        reverse=True,
    )
    clones = jnp.concatenate([clones, last_clone[None]])
    return bps_steps, clones, path_log_score


@jax.jit
def _viterbi_pass_dense(
    T: jax.Array,
    starts: jax.Array,
    clone_mask: jax.Array,
    observations: jax.Array,
    actions: jax.Array,
    rng_key: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Viterbi decoding with the canonical dense dynamic-slice kernel."""
    max_clones = clone_mask.shape[-1]
    T_t_padded = _pad_transition_matrix_forward(T, max_clones)
    return _viterbi_pass_dense_from_padded(
        T_t_padded,
        starts,
        clone_mask,
        observations,
        actions,
        rng_key,
    )


def _viterbi_decode_dense_segments_impl(
    T: jax.Array,
    starts: jax.Array,
    clone_mask: jax.Array,
    observations: jax.Array,
    actions: jax.Array,
    rng_keys: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Decode independent split Viterbi segments using one padded T per call."""
    max_clones = clone_mask.shape[-1]
    T_t_padded = _pad_transition_matrix_forward(T, max_clones)

    def one_segment(obs_segment: jax.Array, action_segment: jax.Array, key: jax.Array):
        bps_steps, clone_seq, path_log_score = _viterbi_pass_dense_from_padded(
            T_t_padded,
            starts,
            clone_mask,
            obs_segment,
            action_segment,
            key,
        )
        return bps_steps, starts[obs_segment] + clone_seq, path_log_score

    return jax.vmap(one_segment)(observations, actions, rng_keys)


_viterbi_decode_dense_segments = jax.jit(_viterbi_decode_dense_segments_impl)


_viterbi_decode_dense_segments_pmap = jax.pmap(
    _viterbi_decode_dense_segments_impl,
    in_axes=(None, None, None, 0, 0, 0),
)


def _random_argmax(scores: jax.Array, mask: jax.Array, key: jax.Array) -> jax.Array:
    valid = mask > 0
    scores_masked = cast(jax.Array, jnp.where(valid, scores, -jnp.inf))
    max_score = jnp.max(scores_masked)
    noise = jax.random.uniform(key, scores.shape, dtype=jnp.float32)
    tied = cast(jax.Array, jnp.where(valid & (scores_masked >= max_score), noise, jnp.float32(-1.0)))
    return jnp.argmax(tied)


def _viterbi_decode_arrays(
    T: jax.Array,
    observations: jax.Array,
    actions: jax.Array,
    n_clones: np.ndarray,
    rng_key: jax.Array,
    *,
    num_splits: int = 1,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    segment_len = validate_num_splits(int(observations.shape[0]), num_splits)
    clone_mask_arr = jnp.asarray(clone_mask(n_clones))
    starts = jnp.asarray(clone_starts(n_clones), dtype=jnp.int32)

    if num_splits == 1:
        bps_steps, clone_seq, path_log_score = _viterbi_pass_dense(
            T,
            starts,
            clone_mask_arr,
            observations,
            actions,
            rng_key,
        )
        return bps_steps, starts[observations] + clone_seq, path_log_score

    observations_split = observations.reshape((num_splits, segment_len))
    actions_split = actions.reshape((num_splits, segment_len))
    keys = jax.random.split(rng_key, num_splits)
    layout = _segment_device_layout(num_splits)
    if layout is not None:
        n_devices, splits_per_device = layout
        bps_steps, states, path_log_scores = _viterbi_decode_dense_segments_pmap(
            T,
            starts,
            clone_mask_arr,
            observations_split.reshape((n_devices, splits_per_device, segment_len)),
            actions_split.reshape((n_devices, splits_per_device, segment_len)),
            keys.reshape((n_devices, splits_per_device, *keys.shape[1:])),
        )
        return bps_steps.reshape(-1), states.reshape(-1), jnp.sum(path_log_scores)

    bps_steps, states, path_log_scores = _viterbi_decode_dense_segments(
        T,
        starts,
        clone_mask_arr,
        observations_split,
        actions_split,
        keys,
    )
    return bps_steps.reshape(-1), states.reshape(-1), jnp.sum(path_log_scores)


def _soft_viterbi_forward_pass(
    T: jax.Array,
    evidence: jax.Array,
    state_emissions: jax.Array,
    actions: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Soft Viterbi forward DP: returns ``(delta, bps_steps, path_log_score)``."""
    n_states = T.shape[1]
    tiny = jnp.finfo(T.dtype).tiny
    pi = jnp.full((n_states,), 1.0 / n_states, dtype=T.dtype)
    init_delta_raw = pi * evidence[0][state_emissions]
    init_scale = jnp.max(init_delta_raw)
    init_delta = init_delta_raw / jnp.maximum(init_scale, tiny)

    def forward_step(delta_t: jax.Array, inputs: tuple[jax.Array, jax.Array]):
        action_t, evidence_next = inputs
        lik_next = evidence_next[state_emissions]
        scores = delta_t[:, None] * T[action_t]
        delta_next_raw = jnp.max(scores, axis=0) * lik_next
        scale_t = jnp.maximum(jnp.max(delta_next_raw), tiny)
        delta_next = delta_next_raw / scale_t
        return delta_next, (delta_next, scale_t)

    _, (delta_tail, scale_tail) = jax.lax.scan(
        forward_step,
        init_delta,
        (actions[:-1], evidence[1:]),
    )
    delta = jnp.concatenate([init_delta[None, :], delta_tail], axis=0)
    last_score = jnp.max(delta[-1])
    scales = jnp.concatenate([init_scale[None], scale_tail], axis=0)
    log_steps = jnp.log(jnp.maximum(scales, tiny))
    log_steps = log_steps.at[-1].add(jnp.log(jnp.maximum(last_score, tiny)))
    bps_steps = -log_steps / jnp.log(2.0)
    path_log_score = jnp.sum(log_steps)
    return delta, bps_steps, path_log_score


def _soft_viterbi_pass(
    T: jax.Array,
    evidence: jax.Array,
    state_emissions: jax.Array,
    actions: jax.Array,
    rng_key: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    n_states = T.shape[1]
    delta, bps_steps, path_log_score = _soft_viterbi_forward_pass(T, evidence, state_emissions, actions)

    last_key, trace_key = jax.random.split(rng_key)
    last_state = _random_argmax(delta[-1], jnp.ones((n_states,), dtype=bool), last_key)

    def traceback_step(
        carry: tuple[jax.Array, jax.Array],
        inputs: tuple[jax.Array, jax.Array],
    ) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
        state_next, key = carry
        delta_t, action_t = inputs
        scores = delta_t * T[action_t, :, state_next]
        step_key, next_key = jax.random.split(key)
        state_t = _random_argmax(scores, jnp.ones((n_states,), dtype=bool), step_key)
        return (state_t, next_key), state_t

    (_, _), states_prefix = jax.lax.scan(
        traceback_step,
        (last_state, trace_key),
        (delta[:-1], actions[:-1]),
        reverse=True,
    )
    states = jnp.concatenate([states_prefix, last_state[None]])
    return bps_steps, states, path_log_score


_SOFT_DECODE_SEGMENT_TARGET_BYTES = 20 * 1024**3


def _soft_seg_batch(segment_len: int, n_states: int, n_segments: int) -> int:
    """Largest segment batch whose resident decode arrays fit the target (>=1, <=n_segments)."""
    per_seg_bytes = n_states * (segment_len + n_states) * 4
    return max(1, min(n_segments, _SOFT_DECODE_SEGMENT_TARGET_BYTES // max(1, per_seg_bytes)))


def _soft_viterbi_map(
    T: jax.Array,
    evidence: jax.Array,
    state_emissions: jax.Array,
    actions: jax.Array,
    keys: jax.Array,
    seg_batch: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Per-segment soft Viterbi, run in batches of ``seg_batch`` segments (bounded resident delta)."""

    def one(seg: tuple[jax.Array, jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array, jax.Array]:
        ev_i, act_i, key_i = seg
        return _soft_viterbi_pass(T, ev_i, state_emissions, act_i, key_i)

    return jax.lax.map(one, (evidence, actions, keys), batch_size=seg_batch)


_soft_viterbi_pass_segments = jax.jit(_soft_viterbi_map, static_argnums=(5,))


_soft_viterbi_pass_segments_pmap = jax.pmap(
    _soft_viterbi_map,
    in_axes=(None, 0, None, 0, 0, None),
    static_broadcasted_argnums=(5,),
)


def _soft_viterbi_decode_arrays(
    T: jax.Array,
    evidence: jax.Array | np.ndarray,
    state_emissions: jax.Array,
    actions: jax.Array,
    rng_key: jax.Array,
    *,
    num_splits: int = 1,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    segment_len = validate_num_splits(int(evidence.shape[0]), num_splits)
    if num_splits == 1:
        return _soft_viterbi_pass(T, jnp.asarray(evidence), state_emissions, actions, rng_key)

    n_obs = evidence.shape[1]
    n_states = int(T.shape[1])
    evidence_split = evidence.reshape((num_splits, segment_len, n_obs))
    actions_split = actions.reshape((num_splits, segment_len))
    keys = jax.random.split(rng_key, num_splits)
    layout = _segment_device_layout(num_splits)
    if layout is not None:
        n_devices, splits_per_device = layout
        seg_batch = _soft_seg_batch(segment_len, n_states, splits_per_device)
        ev = evidence_split.reshape((n_devices, splits_per_device, segment_len, n_obs))
        act = actions_split.reshape((n_devices, splits_per_device, segment_len))
        ky = np.asarray(keys).reshape((n_devices, splits_per_device, *keys.shape[1:]))
        bps_groups: list[np.ndarray] = []
        state_groups: list[np.ndarray] = []
        log_total = 0.0
        for start in range(0, splits_per_device, seg_batch):
            end = min(start + seg_batch, splits_per_device)
            g = end - start
            pad = seg_batch - g
            ev_g, act_g, ky_g = ev[:, start:end], act[:, start:end], ky[:, start:end]
            if pad:
                ev_g = np.concatenate([ev_g, np.repeat(ev_g[:, -1:], pad, axis=1)], axis=1)
                act_g = np.concatenate([act_g, np.repeat(act_g[:, -1:], pad, axis=1)], axis=1)
                ky_g = np.concatenate([ky_g, np.repeat(ky_g[:, -1:], pad, axis=1)], axis=1)
            b, s, pls = _soft_viterbi_pass_segments_pmap(
                T, jnp.asarray(ev_g), state_emissions, jnp.asarray(act_g), jnp.asarray(ky_g), seg_batch
            )
            bps_groups.append(np.asarray(b)[:, :g])
            state_groups.append(np.asarray(s)[:, :g])
            log_total += float(jnp.sum(pls[:, :g]))
        bps_all = np.concatenate(bps_groups, axis=1)
        states_all = np.concatenate(state_groups, axis=1)
        return jnp.asarray(bps_all).reshape(-1), jnp.asarray(states_all).reshape(-1), jnp.asarray(log_total)

    seg_batch = _soft_seg_batch(segment_len, n_states, num_splits)
    bps_steps, states, path_log_scores = _soft_viterbi_pass_segments(
        T, evidence_split, state_emissions, actions_split, keys, seg_batch
    )
    return bps_steps.reshape(-1), states.reshape(-1), jnp.sum(path_log_scores)


@validate_call(config={"arbitrary_types_allowed": True})
def viterbi_decode_with_bps(
    model: dict[str, Any],
    observations: Any,
    actions: Any,
    *,
    seed: IntLike = 0,
    rng_key: jax.Array | None = None,
    num_splits: PositiveInt = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode the Viterbi path and return its per-step costs."""
    validate_sequence_pair(observations, actions)

    T = jnp.asarray(model["T"])
    n_obs = int(model["n_observations"])
    n_clones = normalize_n_clones(model["n_clones"], n_obs)
    key = jax.random.PRNGKey(seed) if rng_key is None else rng_key

    if is_soft_evidence(observations):
        evidence, _ = validate_soft_evidence_host(
            observations,
            name="observations",
            n_observations=n_obs,
        )
        act_seq, _ = validate_ids(
            actions,
            name="actions",
            max_allowed=int(model["n_actions"]),
        )
        if evidence.shape[0] == 0:
            raise ValueError("observations and actions must be nonempty.")
        state_emissions = jnp.asarray(state_emission_ids(n_clones), dtype=jnp.int32)
        bps_steps, state_seq, _ = _soft_viterbi_decode_arrays(
            T,
            evidence,
            state_emissions,
            act_seq,
            key,
            num_splits=int(num_splits),
        )
        return np.asarray(bps_steps, dtype=np.float32), np.asarray(state_seq)

    obs_seq, _ = validate_ids(
        observations,
        name="observations",
        max_allowed=int(model["n_observations"]),
    )
    act_seq, _ = validate_ids(
        actions,
        name="actions",
        max_allowed=int(model["n_actions"]),
    )
    if obs_seq.shape[0] == 0:
        raise ValueError("observations and actions must be nonempty.")

    bps_steps, state_seq, _ = _viterbi_decode_arrays(T, obs_seq, act_seq, n_clones, key, num_splits=int(num_splits))
    return np.asarray(bps_steps, dtype=np.float32), np.asarray(state_seq)


def _observed_dests_by_action_source(
    observations: np.ndarray,
    actions: np.ndarray,
    valid_transition_mask: np.ndarray | None = None,
) -> dict[tuple[int, int], set[int]]:
    """Catalog ``(action, src_observation) -> {dst_observation, …}`` from a walk."""
    validate_sequence_pair(observations, actions)
    transition_actions = actions[:-1]
    source_observations = observations[:-1]
    destination_observations = observations[1:]
    if valid_transition_mask is not None:
        valid = np.asarray(valid_transition_mask, dtype=bool)
        if valid.shape != (len(observations) - 1,):
            raise ValueError(f"valid_transition_mask must have shape {(len(observations) - 1,)}, got {valid.shape}.")
        transition_actions = transition_actions[valid]
        source_observations = source_observations[valid]
        destination_observations = destination_observations[valid]

    observed: dict[tuple[int, int], set[int]] = {}
    for action, src_obs, dst_obs in zip(
        transition_actions,
        source_observations,
        destination_observations,
        strict=True,
    ):
        observed.setdefault((int(action), int(src_obs)), set()).add(int(dst_obs))
    return observed


def _expand_transition_support(
    *,
    observed: dict[tuple[int, int], set[int]],
    observed_dests_by_action: dict[int, set[int]],
    n_actions: int,
    n_clones: np.ndarray,
) -> np.ndarray:
    """Expand observed ``(action, src_obs) -> {dst_obs}`` links into a clone-state support mask using the shared 3-tier fallback."""
    starts = clone_starts(n_clones)
    n_states = int(n_clones.sum())

    def destination_states(dst_observations: Iterable[int]) -> np.ndarray:
        return np.concatenate(
            [np.arange(starts[dst_obs], starts[dst_obs + 1], dtype=np.int32) for dst_obs in sorted(dst_observations)]
        )

    transition_support = np.zeros((n_actions, n_states, n_states), dtype=bool)
    for action in range(n_actions):
        for src_obs, _src_clone_count in enumerate(n_clones):
            dst_observations = observed.get((action, src_obs))
            if dst_observations:
                dst_states = destination_states(dst_observations)
            elif action in observed_dests_by_action:
                dst_states = destination_states(observed_dests_by_action[action])
            else:
                dst_states = np.arange(n_states, dtype=np.int32)
            src_states = np.arange(starts[src_obs], starts[src_obs + 1], dtype=np.int32)
            transition_support[action, src_states[:, None], dst_states[None, :]] = True

    return transition_support


def build_transition_support(
    *,
    sparse_transition_support: bool,
    observations: np.ndarray,
    actions: np.ndarray,
    n_actions: int,
    n_clones: np.ndarray,
    valid_transition_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return the per-row destination support mask for the M-step."""
    n_states = int(n_clones.sum())
    if not sparse_transition_support:
        return np.ones((n_actions, n_states, n_states), dtype=bool)

    observed = _observed_dests_by_action_source(
        observations,
        actions,
        valid_transition_mask,
    )
    observed_dests_by_action: dict[int, set[int]] = {}
    for (action, _src_obs), dst_observations in observed.items():
        observed_dests_by_action.setdefault(action, set()).update(dst_observations)
    return _expand_transition_support(
        observed=observed,
        observed_dests_by_action=observed_dests_by_action,
        n_actions=n_actions,
        n_clones=n_clones,
    )


_F32_EXACT_COUNT_LIMIT = 1 << 24


def build_transition_support_soft_evidence(
    *,
    sparse_transition_support: bool,
    evidence: np.ndarray,
    actions: np.ndarray,
    n_actions: int,
    n_clones: np.ndarray,
    active_threshold: float = 0.0,
    valid_transition_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return a transition-support mask for 2-D soft evidence."""
    if not sparse_transition_support:
        return np.ones((n_actions, int(n_clones.sum()), int(n_clones.sum())), dtype=bool)
    if evidence.ndim != 2:
        raise ValueError("evidence must be a 2D array.")
    if evidence.shape[0] != actions.shape[0]:
        raise ValueError("evidence and actions must have the same length.")
    if evidence.shape[1] != n_clones.shape[0]:
        raise ValueError("evidence column count must match len(n_clones).")

    active = evidence > active_threshold
    src, dst = active[:-1], active[1:]
    acts = np.asarray(actions)[:-1]
    valid = src.any(axis=1) & dst.any(axis=1)
    if valid_transition_mask is not None:
        boundary_valid = np.asarray(valid_transition_mask, dtype=bool)
        if boundary_valid.shape != valid.shape:
            raise ValueError(f"valid_transition_mask must have shape {valid.shape}, got {boundary_valid.shape}.")
        valid &= boundary_valid
    n_obs = int(n_clones.shape[0])

    obs_support = np.zeros((n_actions, n_obs, n_obs), dtype=bool)
    for action in range(n_actions):
        step_ids = np.flatnonzero((acts == action) & valid)
        if step_ids.size == 0:
            obs_support[action] = True
            continue
        pair = np.zeros((n_obs, n_obs), dtype=bool)
        for start in range(0, int(step_ids.size), _F32_EXACT_COUNT_LIMIT):
            block = step_ids[start : start + _F32_EXACT_COUNT_LIMIT]
            pair |= (src[block].astype(np.float32).T @ dst[block].astype(np.float32)) > 0.0
        row_observed = pair.any(axis=1)
        obs_support[action, row_observed] = pair[row_observed]
        obs_support[action, ~row_observed] = dst[step_ids].any(axis=0)
    return np.repeat(np.repeat(obs_support, n_clones, axis=1), n_clones, axis=2)


def _eval_bps_hard_segment(
    T: jax.Array,
    starts: jax.Array,
    clone_mask: jax.Array,
    obs_segment: jax.Array,
    action_segment: jax.Array,
    sequence_starts: jax.Array | None = None,
) -> jax.Array:
    """Forward-filter BPS for one hard-evidence segment (terminal action dropped)."""
    initial_mask = clone_mask[obs_segment[0]].astype(T.dtype)
    alpha_start = initial_mask / jnp.maximum(jnp.sum(initial_mask), jnp.asarray(1.0, dtype=T.dtype))
    _, c_tail = forward_pass_masked_dense(
        T,
        starts,
        clone_mask,
        alpha_start,
        obs_segment,
        action_segment[:-1],
        sequence_starts,
    )
    c0 = jnp.asarray([jnp.sum(initial_mask) / jnp.sum(clone_mask)], dtype=T.dtype)
    c = jnp.concatenate([c0, c_tail])
    return -jnp.log(jnp.maximum(c, jnp.finfo(T.dtype).tiny)) / jnp.log(2.0)


def _eval_bps_soft_segment(
    T: jax.Array,
    evidence_segment: jax.Array,
    state_emissions: jax.Array,
    action_segment: jax.Array,
    sequence_starts: jax.Array | None = None,
) -> jax.Array:
    """Forward-filter BPS for one soft-evidence segment (terminal action dropped)."""
    tiny = jnp.finfo(T.dtype).tiny
    pi = jnp.full((T.shape[1],), 1.0 / T.shape[1], dtype=T.dtype)
    init_raw = pi * evidence_segment[0][state_emissions]
    p0 = jnp.sum(init_raw)
    alpha0 = init_raw / jnp.maximum(p0, tiny)

    reset_tail = (
        jnp.zeros(evidence_segment.shape[0] - 1, dtype=bool) if sequence_starts is None else sequence_starts[1:]
    )

    def step(alpha_t: jax.Array, inputs: tuple[jax.Array, jax.Array, jax.Array]):
        action_t, evidence_next, reset = inputs
        pred = alpha_t @ T[action_t]
        raw = pred * evidence_next[state_emissions]
        p_t = jnp.sum(raw)
        alpha_next = raw / jnp.maximum(p_t, tiny)
        if sequence_starts is not None:
            reset_raw = pi * evidence_next[state_emissions]
            reset_probability = jnp.sum(reset_raw)
            alpha_reset = reset_raw / jnp.maximum(reset_probability, tiny)
            alpha_next = jnp.where(reset, alpha_reset, alpha_next)
            p_t = jnp.where(reset, reset_probability, p_t)
        return alpha_next, p_t

    _, p_tail = jax.lax.scan(step, alpha0, (action_segment[:-1], evidence_segment[1:], reset_tail))
    p_obs = jnp.concatenate([p0[None], p_tail], axis=0)
    return -jnp.log(jnp.maximum(p_obs, tiny)) / jnp.log(2.0)


def _eval_bps_hard_segments_impl(
    T: jax.Array,
    starts: jax.Array,
    clone_mask: jax.Array,
    observations: jax.Array,
    actions: jax.Array,
    sequence_starts: jax.Array | None = None,
) -> jax.Array:
    return jax.vmap(lambda o, a, r: _eval_bps_hard_segment(T, starts, clone_mask, o, a, r))(
        observations,
        actions,
        sequence_starts,
    )


def _eval_bps_soft_segments_impl(
    T: jax.Array,
    evidence: jax.Array,
    state_emissions: jax.Array,
    actions: jax.Array,
    sequence_starts: jax.Array | None = None,
) -> jax.Array:
    return jax.vmap(lambda ev, a, r: _eval_bps_soft_segment(T, ev, state_emissions, a, r))(
        evidence,
        actions,
        sequence_starts,
    )


_eval_bps_hard_segment_jit = jax.jit(_eval_bps_hard_segment)


_eval_bps_soft_segment_jit = jax.jit(_eval_bps_soft_segment)


_eval_bps_hard_segments = jax.jit(_eval_bps_hard_segments_impl)


_eval_bps_soft_segments = jax.jit(_eval_bps_soft_segments_impl)


_eval_bps_hard_segments_pmap = jax.pmap(
    _eval_bps_hard_segments_impl,
    in_axes=(None, None, None, 0, 0, 0),
)


_eval_bps_soft_segments_pmap = jax.pmap(
    _eval_bps_soft_segments_impl,
    in_axes=(None, 0, None, 0, 0),
)


def eval_bps(
    T: np.ndarray | jax.Array,
    observations: np.ndarray | jax.Array,
    actions: np.ndarray | jax.Array,
    *,
    n_clones: int | Sequence[int] | np.ndarray,
    num_splits: int = 1,
    sequence_starts: np.ndarray | jax.Array | None = None,
) -> np.ndarray:
    """Evaluate forward-filtering costs in bits for each observation step."""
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
        validate_num_splits(int(evidence.shape[0]), num_splits)
        reset_seq = validate_sequence_starts(sequence_starts, int(evidence.shape[0]))
        state_emissions = jnp.asarray(state_emission_ids(n_clones_np), dtype=jnp.int32)
        evidence = jnp.asarray(evidence, dtype=T.dtype)

        if num_splits == 1:
            bps_steps = _eval_bps_soft_segment_jit(T, evidence, state_emissions, act_seq, reset_seq)
        else:
            segment_len = int(evidence.shape[0]) // int(num_splits)
            evid_split = evidence.reshape((num_splits, segment_len, evidence.shape[1]))
            actions_split = act_seq.reshape((num_splits, segment_len))
            reset_split = None if reset_seq is None else reset_seq.reshape((num_splits, segment_len))
            layout = _segment_device_layout(num_splits)
            if layout is not None:
                n_devices, splits_per_device = layout
                evidence_devices = evid_split.reshape((n_devices, splits_per_device, segment_len, evidence.shape[1]))
                action_devices = actions_split.reshape((n_devices, splits_per_device, segment_len))
                reset_devices = (
                    None if reset_split is None else reset_split.reshape((n_devices, splits_per_device, segment_len))
                )
                bps_steps = _eval_bps_soft_segments_pmap(
                    T,
                    evidence_devices,
                    state_emissions,
                    action_devices,
                    reset_devices,
                ).reshape(-1)
            else:
                bps_steps = _eval_bps_soft_segments(
                    T,
                    evid_split,
                    state_emissions,
                    actions_split,
                    reset_split,
                ).reshape(-1)
        return np.asarray(bps_steps, dtype=np.float32)

    obs_seq, _ = validate_ids(observations, name="observations", max_allowed=n_obs)
    act_seq, _ = validate_ids(actions, name="actions", max_allowed=n_actions)
    if obs_seq.shape[0] == 0:
        raise ValueError("observations and actions must be nonempty.")
    segment_len = validate_num_splits(int(obs_seq.shape[0]), num_splits)
    reset_seq = validate_sequence_starts(sequence_starts, int(obs_seq.shape[0]))

    clone_mask_arr = jnp.asarray(clone_mask(n_clones_np))
    starts = jnp.asarray(clone_starts(n_clones_np), dtype=jnp.int32)

    if num_splits == 1:
        bps_steps = _eval_bps_hard_segment_jit(T, starts, clone_mask_arr, obs_seq, act_seq, reset_seq)
    else:
        observations_split = obs_seq.reshape((num_splits, segment_len))
        actions_split = act_seq.reshape((num_splits, segment_len))
        reset_split = None if reset_seq is None else reset_seq.reshape((num_splits, segment_len))
        layout = _segment_device_layout(num_splits)
        if layout is not None:
            n_devices, splits_per_device = layout
            observation_devices = observations_split.reshape((n_devices, splits_per_device, segment_len))
            action_devices = actions_split.reshape((n_devices, splits_per_device, segment_len))
            reset_devices = (
                None if reset_split is None else reset_split.reshape((n_devices, splits_per_device, segment_len))
            )
            bps_steps = _eval_bps_hard_segments_pmap(
                T,
                starts,
                clone_mask_arr,
                observation_devices,
                action_devices,
                reset_devices,
            ).reshape(-1)
        else:
            bps_steps = _eval_bps_hard_segments(
                T,
                starts,
                clone_mask_arr,
                observations_split,
                actions_split,
                reset_split,
            ).reshape(-1)
    return np.asarray(bps_steps, dtype=np.float32)


@validate_call(config={"arbitrary_types_allowed": True})
def predict_next_observation(
    T: Any,
    n_clones: Any,
    context_observations: Any,
    context_actions: Any,
    next_action: IntLike,
    pi: Any = None,
) -> np.ndarray:
    """Predict the next hard-evidence observation distribution from a context."""
    transition = np.asarray(T, dtype=np.float32)
    if transition.ndim != 3 or transition.shape[1] != transition.shape[2]:
        raise ValueError("T must have shape (n_actions, n_states, n_states).")
    n_actions = int(transition.shape[0])
    n_states = int(transition.shape[1])
    n_clones_np = clone_counts_for_state_count(n_clones, n_states)
    n_obs = int(n_clones_np.shape[0])

    observations_raw = np.asarray(context_observations)
    actions_raw = np.asarray(context_actions)
    if observations_raw.ndim != 1 or observations_raw.size == 0:
        raise ValueError("context_observations must be a non-empty 1D array.")
    if actions_raw.ndim != 1:
        raise ValueError("context_actions must be a 1D array.")
    if actions_raw.size != observations_raw.size - 1:
        raise ValueError("context_actions length must equal len(context_observations) - 1.")
    obs_seq, _ = validate_ids(observations_raw, name="context_observations", max_allowed=n_obs)
    act_seq, _ = validate_ids(actions_raw, name="context_actions", max_allowed=n_actions)
    observations = np.asarray(obs_seq)
    actions = np.asarray(act_seq)
    if not 0 <= next_action < n_actions:
        raise ValueError(f"next_action must be in 0..{n_actions - 1}.")

    emission = default_emission_matrix(n_clones_np)
    starts = clone_starts(n_clones_np)
    first_obs = int(observations[0])
    if pi is None:
        start, end = starts[first_obs], starts[first_obs + 1]
        belief = np.zeros(n_states, dtype=np.float32)
        belief[start:end] = 1.0 / float(end - start)
    else:
        belief = np.asarray(pi, dtype=np.float32)
        if belief.ndim != 1 or belief.size != n_states:
            raise ValueError(f"pi must be a 1D array of length {n_states}.")
        belief = belief * emission[:, first_obs]
        belief_sum = belief.sum()
        if belief_sum == 0.0:
            raise RuntimeError("belief collapsed; pi is inconsistent with first observation.")
        belief /= belief_sum

    for action, obs in zip(actions, observations[1:], strict=True):
        belief = (belief @ transition[int(action)]) * emission[:, int(obs)]
        belief_sum = belief.sum()
        if belief_sum == 0.0:
            raise RuntimeError("belief collapsed; context is inconsistent with learned model.")
        belief /= belief_sum

    return (belief @ transition[next_action]) @ emission
