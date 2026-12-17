"""Train action-conditioned clone transitions by gradient descent on squared, row-normalized parameters."""

from __future__ import annotations

import gc
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Callable, Literal, cast

import jax
import jax.numpy as jnp
import numpy as np
import optax
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass as pydantic_dataclass

from .cscg_shared import (
    BoolLike,
    FloatLike,
    IntLike,
    NonNegFloat,
    NonNegInt,
    PositiveInt,
    build_transition_support,
    build_transition_support_soft_evidence,
    clone_counts_for_state_count,
    clone_mask,
    clone_starts,
    eval_bps,
    is_soft_evidence,
    normalize_n_clones,
    state_emission_ids,
    validate_ids,
    validate_num_splits,
    validate_sequence_pair,
    validate_sequence_starts,
    validate_soft_evidence,
    validate_soft_evidence_host,
)

__all__ = [
    "CscgSgdConfig",
    "CscgSgdProgress",
    "CscgSgdResult",
    "cscg_sgd",
    "transition_matrix_from_u",
    "filter_usage",
    "eval_bps",
    "build_transition_support",
    "build_transition_support_soft_evidence",
]

_TINY = float(np.finfo(np.float32).tiny)
_T_FLOOR = 1e-30
_LOG2 = float(np.log(2.0))


@pydantic_dataclass(frozen=True, config=ConfigDict(arbitrary_types_allowed=True, extra="forbid"))
class CscgSgdConfig:
    """Training hyperparameters. A scalar clone count applies to every observation, or pass one count per observation."""

    n_clones: Any
    learning_rate: FloatLike = 1.0
    n_steps: NonNegInt = 3000
    batch_size: PositiveInt = 256
    chunk_len: PositiveInt = 160
    init_tau: FloatLike = 2.5
    usage_reg: NonNegFloat = 0.0
    usage_reg_start_frac: NonNegFloat = 0.0
    sparse_transition_support: BoolLike = True
    soft_active_threshold: NonNegFloat = 0.0
    schedule: Literal["constant", "cosine"] = "cosine"
    renorm: BoolLike = True
    seed: IntLike = 0
    data_parallel: BoolLike = True
    remat: BoolLike = False
    probe_every: NonNegInt = 0
    probe_num_splits: NonNegInt = 0
    probe_batches: NonNegInt = 0
    probe_loss_window: NonNegInt = 0
    restore_best_probe: BoolLike = False
    verbose_every: NonNegInt = 100
    active_state_threshold: FloatLike = 1.0
    compute_usage: BoolLike = True


@dataclass(frozen=True)
class CscgSgdProgress:
    """One progress sample emitted by ``cscg_sgd``'s callback."""

    iteration: int
    iteration_elapsed_s: float
    train_loss_bps: float
    train_bps: float | None


@dataclass(frozen=True)
class CscgSgdResult:
    """Result of an SGD fit."""

    T: np.ndarray
    u: np.ndarray
    transition_support: np.ndarray
    n_clones: np.ndarray
    train_bps_history: list[float]
    probe_iterations: list[int]
    best_probe_iteration: int | None
    best_probe_bps: float | None
    restored_best_probe: bool
    train_loss_history: list[float]
    train_loss_iterations: list[int]
    usage: np.ndarray
    active_states: int
    elapsed: float


def transition_matrix_from_u(u: jax.Array, transition_support: jax.Array | None = None) -> jax.Array:
    """Row-stochastic ``T`` from the free parameter: ``u**2`` masked to the support, then row-normalized."""
    w = jnp.square(u)
    if transition_support is not None:
        w = w * transition_support.astype(w.dtype)
    return w / jnp.maximum(jnp.sum(w, axis=-1, keepdims=True), _TINY)


def _floor_u(u: jax.Array, transition_support: jax.Array) -> jax.Array:
    """Keep supported transition probabilities near or above 1e-30 without changing signs.

    For a transition used by the data, the log-loss gradient scales as 2/u.
    Keeping tiny entries away from zero prevents Adam's squared gradient from overflowing.
    """
    row = jnp.sum(jnp.square(u) * transition_support.astype(u.dtype), axis=-1, keepdims=True)
    floor = jnp.sqrt(jnp.maximum(_T_FLOOR * row, _TINY))
    return jnp.where(transition_support & (jnp.abs(u) < floor), jnp.where(u < 0, -floor, floor), u)


def _cut_unreachable(pred: jax.Array) -> jax.Array:
    """Stop gradients through unreachable states before the backward pass can overflow.

    Treat predictions below the smallest normal float32 as zero on both CPU and GPU.
    """
    return jnp.where(pred >= _TINY, pred, 0.0)


def _renorm(u: jax.Array, transition_support: jax.Array) -> jax.Array:
    """Rescale each support-masked row of ``u`` to unit L2 norm."""
    support = transition_support.astype(u.dtype)
    norm = jnp.sqrt(jnp.sum(jnp.square(u) * support, axis=-1, keepdims=True))
    normalized = u / jnp.maximum(norm, _TINY)
    support_size = jnp.sum(support, axis=-1, keepdims=True)
    fallback = support / jnp.sqrt(jnp.maximum(support_size, 1.0))
    valid = jnp.isfinite(norm) & (norm > 0.0)
    return jnp.where(valid, normalized, fallback)


def _auto_probe_splits(sequence_length: int, target: int = 512, min_segment: int = 256) -> int:
    """Largest split count <= target with segments >= min_segment steps."""
    n_dev = jax.local_device_count()
    cap = max(min(target, sequence_length // min_segment), 1)
    for cand in range(cap, 0, -1):
        if sequence_length % cand == 0 and (cand % n_dev == 0 or cand == 1):
            return cand
    return 1


def _batch_sharding(batch_size: int) -> jax.sharding.NamedSharding | None:
    """Batch sharding over local devices, or None when it does not apply (single device, or batch not divisible by the device count — data parallelism is a performance knob, so fall back to single-device)."""
    n_dev = jax.local_device_count()
    if n_dev <= 1 or batch_size % n_dev != 0:
        return None
    mesh = jax.sharding.Mesh(np.asarray(jax.local_devices()), ("b",))
    return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("b"))


def _replicated(sharding: jax.sharding.NamedSharding) -> jax.sharding.NamedSharding:
    return jax.sharding.NamedSharding(sharding.mesh, jax.sharding.PartitionSpec())


@dataclass(frozen=True)
class _SequenceLayout:
    """Compact valid-start mapping for explicitly independent sequences."""

    offsets: np.ndarray
    cumulative_valid_starts: np.ndarray


@dataclass(frozen=True)
class _ShardedSequenceLayout:
    """Per-row-shard valid-start mapping and objective weights."""

    local_offsets: np.ndarray
    cumulative_valid_starts: np.ndarray
    device_weights: np.ndarray


def _prepare_sequence_layout(
    sequence_lengths: Sequence[int] | np.ndarray | jax.Array,
    *,
    sequence_length: int,
    chunk_len: int,
) -> _SequenceLayout:
    raw_lengths = np.asarray(sequence_lengths)
    if raw_lengths.ndim != 1 or raw_lengths.size == 0:
        raise ValueError("sequence_lengths must be a nonempty 1-D integer sequence.")
    if not np.issubdtype(raw_lengths.dtype, np.integer):
        raise ValueError("sequence_lengths must contain integers.")
    lengths = raw_lengths.astype(np.int64, copy=False)
    if np.any(lengths <= 0):
        raise ValueError("sequence_lengths must contain only positive lengths.")
    total_length = int(lengths.sum())
    if total_length != sequence_length:
        raise ValueError(f"sequence_lengths must sum to {sequence_length}, got {total_length}.")

    too_short = np.flatnonzero(lengths < chunk_len + 1)
    if too_short.size:
        index = int(too_short[0])
        raise ValueError(
            f"sequence_lengths[{index}]={int(lengths[index])} is too short for "
            f"chunk_len={chunk_len}; every sequence needs at least {chunk_len + 1} rows."
        )

    offsets64 = np.concatenate((np.asarray([0], dtype=np.int64), np.cumsum(lengths[:-1])))
    valid_counts64 = lengths - chunk_len
    cumulative64 = np.cumsum(valid_counts64)

    return _SequenceLayout(
        offsets=offsets64.astype(np.int32),
        cumulative_valid_starts=cumulative64.astype(np.int32),
    )


def _sample_sequence_chunk_starts(
    key: jax.Array,
    batch_size: int,
    layout: _SequenceLayout,
) -> jax.Array:
    """Sample uniformly over the union of all valid within-sequence starts."""
    ordinal = jax.random.randint(
        key,
        (batch_size,),
        0,
        int(layout.cumulative_valid_starts[-1]),
        dtype=jnp.int32,
    )
    cumulative = jnp.asarray(layout.cumulative_valid_starts, dtype=jnp.int32)
    sequence_index = jnp.searchsorted(cumulative, ordinal, side="right")
    preceding = jnp.concatenate((jnp.asarray([0], dtype=jnp.int32), cumulative[:-1]))
    local_offset = ordinal - preceding[sequence_index]
    offsets = jnp.asarray(layout.offsets, dtype=jnp.int32)
    return offsets[sequence_index] + local_offset


def _prepare_sharded_sequence_layout(
    layout: _SequenceLayout,
    *,
    local_length: int,
    n_devices: int,
) -> _ShardedSequenceLayout:
    """Assign every global valid start to the row shard containing it."""
    preceding = np.concatenate((np.asarray([0], dtype=np.int32), layout.cumulative_valid_starts[:-1]))
    valid_counts = layout.cumulative_valid_starts - preceding
    valid_ends = layout.offsets + valid_counts
    shard_starts = np.arange(n_devices, dtype=np.int32)[:, None] * local_length
    shard_ends = shard_starts + local_length
    local_starts = np.maximum(layout.offsets[None, :], shard_starts)
    local_ends = np.minimum(valid_ends[None, :], shard_ends)
    local_counts = np.maximum(local_ends - local_starts, 0)
    cumulative = np.cumsum(local_counts, axis=1, dtype=np.int32)
    owned_counts = cumulative[:, -1]
    total_valid = int(layout.cumulative_valid_starts[-1])
    idle_devices = np.flatnonzero(owned_counts == 0)
    if idle_devices.size:
        warnings.warn(
            f"{idle_devices.size} of {n_devices} data-parallel devices own no valid multi-sequence chunk starts; "
            "they will run zero-weight placeholder batches.",
            RuntimeWarning,
            stacklevel=2,
        )
    return _ShardedSequenceLayout(
        local_offsets=(local_starts - shard_starts).astype(np.int32),
        cumulative_valid_starts=cumulative,
        device_weights=(n_devices * owned_counts / total_valid).astype(np.float32),
    )


def _sample_sharded_sequence_chunk_starts(
    key: jax.Array,
    batch_size: int,
    layout: _ShardedSequenceLayout,
    device_index: jax.Array,
) -> jax.Array:
    """Sample uniformly from one device's owned valid starts."""
    cumulative = jnp.asarray(layout.cumulative_valid_starts, dtype=jnp.int32)[device_index]
    total_valid = cumulative[-1]
    ordinal = jax.random.randint(
        key,
        (batch_size,),
        0,
        jnp.maximum(total_valid, 1),
        dtype=jnp.int32,
    )
    sequence_index = jnp.searchsorted(cumulative, ordinal, side="right")
    sequence_index = jnp.minimum(sequence_index, cumulative.shape[0] - 1)
    preceding = jnp.concatenate((jnp.asarray([0], dtype=jnp.int32), cumulative[:-1]))
    local_offsets = jnp.asarray(layout.local_offsets, dtype=jnp.int32)[device_index]
    starts = local_offsets[sequence_index] + ordinal - preceding[sequence_index]
    return jnp.where(total_valid > 0, starts, 0)


def _device_put_forward_halo_blocks(
    values: np.ndarray,
    *,
    sequence_length: int,
    local_length: int,
    halo_length: int,
    sharding: jax.sharding.NamedSharding,
) -> jax.Array:
    """Row-shard ``values`` with a forward halo, without a full host copy."""
    block_length = local_length + halo_length
    global_shape = (sharding.mesh.size * block_length, *values.shape[1:])

    def shard_data(index: Any) -> np.ndarray:
        assert index is not None
        logical_start = int(index[0].start)
        device_index = logical_start // block_length
        source_start = device_index * local_length
        source_stop = min(source_start + block_length, sequence_length)
        block = np.asarray(values[source_start:source_stop])
        missing = block_length - int(block.shape[0])
        if missing:
            block = np.pad(block, ((0, missing), *((0, 0),) * (block.ndim - 1)))
        return block

    return jax.make_array_from_callback(global_shape, sharding, shard_data, dtype=values.dtype)


def _make_hard_chunk_loss(
    n_clones: np.ndarray,
    n_states: int,
    obs: jax.Array,
    actions: jax.Array,
    chunk_len: int,
    batch_size: int,
    usage_reg: float,
    remat: bool,
    usage_axis_name: str | None = None,
) -> Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    starts = jnp.asarray(clone_starts(n_clones), dtype=jnp.int32)
    max_c = int(n_clones.max())
    idx_table = jnp.minimum(starts[:-1, None] + jnp.arange(max_c, dtype=jnp.int32)[None, :], n_states - 1)
    valid = jnp.asarray(clone_mask(n_clones))
    counts = jnp.asarray(n_clones, dtype=jnp.float32)
    rows_b = jnp.arange(batch_size, dtype=jnp.int32)[:, None]

    def chunk_loss(T: jax.Array, chunk_starts: jax.Array) -> tuple[jax.Array, jax.Array]:
        pos = chunk_starts[:, None] + jnp.arange(chunk_len + 1, dtype=jnp.int32)[None, :]
        xo = obs[pos]
        xa = actions[pos[:, :-1]]
        T_flat = T.reshape(-1)

        v0 = valid[xo[:, 0]].astype(jnp.float32)
        alpha0 = v0 / jnp.maximum(counts[xo[:, 0]][:, None], 1.0)
        usage0 = jnp.zeros((batch_size, n_states), dtype=jnp.float32)

        def step(carry: tuple[jax.Array, jax.Array], inp: tuple[jax.Array, jax.Array, jax.Array]):
            alpha, usage = carry
            a_t, o_t, o_n = inp
            src = idx_table[o_t]
            dst = idx_table[o_n]
            flat = (a_t[:, None, None] * n_states + src[:, :, None]) * n_states + dst[:, None, :]
            block = jnp.take(T_flat, flat.reshape(batch_size, -1), axis=0).reshape(batch_size, max_c, max_c)
            pred = _cut_unreachable(jnp.einsum("bi,bij->bj", alpha, block))
            mask = valid[o_n].astype(jnp.float32)
            scale = jax.lax.stop_gradient(jnp.maximum(jnp.max(pred * mask, axis=-1), _TINY))
            raw = pred * (mask / scale[:, None])
            p = jnp.maximum(jnp.sum(raw, axis=-1), _TINY / scale)
            alpha_n = raw / p[:, None]
            if usage_reg > 0.0:
                usage = usage.at[rows_b, dst].add(alpha_n)
            return (alpha_n, usage), -(jnp.log(p) + jnp.log(scale)) / _LOG2

        step_fn = jax.checkpoint(step) if remat else step
        (_, usage), bits = jax.lax.scan(step_fn, (alpha0, usage0), (xa.T, xo[:, :-1].T, xo[:, 1:].T))
        nll = jnp.mean(bits)
        loss = nll
        if usage_reg > 0.0:
            p_state = jnp.sum(usage, axis=0)
            if usage_axis_name is not None:
                p_state = jax.lax.psum(p_state, usage_axis_name)
            p_state = p_state / jnp.maximum(jnp.sum(p_state), _TINY)
            entropy = -jnp.sum(p_state * jnp.log(jnp.maximum(p_state, _TINY)))
            loss = nll + usage_reg * entropy
        return loss, nll

    return chunk_loss


def _make_soft_chunk_loss(
    n_clones: np.ndarray,
    n_actions: int,
    chunk_len: int,
    batch_size: int,
    usage_reg: float,
    remat: bool,
    usage_axis_name: str | None = None,
    device_weights: np.ndarray | None = None,
) -> Callable[[jax.Array, jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    state_emissions = jnp.asarray(state_emission_ids(n_clones), dtype=jnp.int32)
    rows = jnp.arange(batch_size, dtype=jnp.int32)
    n_states = int(n_clones.sum())

    def chunk_loss(
        T: jax.Array, chunk_starts: jax.Array, evidence: jax.Array, actions: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        pos = chunk_starts[:, None] + jnp.arange(chunk_len + 1, dtype=jnp.int32)[None, :]
        liks = evidence[pos][:, :, state_emissions]
        xa = actions[pos[:, :-1]]

        raw0 = liks[:, 0, :]
        alpha0 = raw0 / jnp.maximum(jnp.sum(raw0, axis=-1, keepdims=True), _TINY)
        usage0 = jnp.zeros((batch_size, n_states), dtype=jnp.float32)

        def step(carry: tuple[jax.Array, jax.Array], inp: tuple[jax.Array, jax.Array]):
            alpha, usage = carry
            a_t, lik_n = inp
            preds = jnp.stack([alpha @ T[v] for v in range(n_actions)])
            pred = _cut_unreachable(preds[a_t, rows])
            raw = pred * lik_n
            scale = jax.lax.stop_gradient(jnp.maximum(jnp.max(raw, axis=-1), _TINY))
            raw = pred * (lik_n / scale[:, None])
            p = jnp.maximum(jnp.sum(raw, axis=-1), _TINY / scale)
            alpha_n = raw / p[:, None]
            if usage_reg > 0.0:
                usage = usage + alpha_n
            return (alpha_n, usage), -(jnp.log(p) + jnp.log(scale)) / _LOG2

        step_fn = jax.checkpoint(step) if remat else step
        (_, usage), bits = jax.lax.scan(step_fn, (alpha0, usage0), (xa.T, jnp.swapaxes(liks[:, 1:, :], 0, 1)))
        nll = jnp.mean(bits)
        if device_weights is None:
            sample_weight: float | jax.Array = 1.0
            weighted_nll = nll
        else:
            assert usage_axis_name is not None
            sample_weight = jnp.asarray(device_weights)[jax.lax.axis_index(usage_axis_name)]
            weighted_nll = sample_weight * nll
        loss = weighted_nll
        if usage_reg > 0.0:
            p_state = sample_weight * jnp.sum(usage, axis=0)
            if usage_axis_name is not None:
                p_state = jax.lax.psum(p_state, usage_axis_name)
            p_state = p_state / jnp.maximum(jnp.sum(p_state), _TINY)
            entropy = -jnp.sum(p_state * jnp.log(jnp.maximum(p_state, _TINY)))
            loss = weighted_nll + usage_reg * entropy
        return loss, weighted_nll

    return chunk_loss


def filter_usage(
    T: np.ndarray | jax.Array,
    observations: np.ndarray | jax.Array,
    actions: np.ndarray | jax.Array,
    *,
    n_clones: int | np.ndarray,
    num_splits: int = 1,
    sequence_starts: np.ndarray | jax.Array | None = None,
) -> np.ndarray:
    """Total forward-filter posterior mass per state (expected visits)."""
    T = jnp.asarray(T, dtype=jnp.float32)
    n_states = int(T.shape[1])
    n_clones_np = clone_counts_for_state_count(n_clones, n_states)
    state_emissions = jnp.asarray(state_emission_ids(n_clones_np), dtype=jnp.int32)

    validate_sequence_pair(observations, actions)
    soft = is_soft_evidence(observations)
    if soft:
        evidence, _ = validate_soft_evidence(
            observations, name="observations", n_observations=int(n_clones_np.shape[0])
        )
        seq_len = int(evidence.shape[0])
        token_seq: jax.Array = evidence
    else:
        obs_seq, _ = validate_ids(observations, name="observations", max_allowed=int(n_clones_np.shape[0]))
        seq_len = int(obs_seq.shape[0])
        token_seq = obs_seq
    act_seq, _ = validate_ids(actions, name="actions", max_allowed=int(T.shape[0]))
    segment_len = validate_num_splits(seq_len, num_splits)
    reset_seq = validate_sequence_starts(sequence_starts, seq_len)
    if reset_seq is not None:
        reset_seq = reset_seq.reshape(num_splits, segment_len)

    def lik_of(token: jax.Array) -> jax.Array:
        if soft:
            return token[state_emissions]
        return (state_emissions == token).astype(jnp.float32)

    n_actions = int(T.shape[0])

    @jax.jit
    def usage_segments(
        T_in: jax.Array,
        tokens: jax.Array,
        acts: jax.Array,
        resets: jax.Array | None,
    ) -> jax.Array:
        def one_segment(
            token_seg: jax.Array,
            act_seg: jax.Array,
            reset_seg: jax.Array | None,
        ) -> jax.Array:
            raw0 = lik_of(token_seg[0])
            alpha0 = raw0 / jnp.maximum(jnp.sum(raw0), _TINY)
            reset_tail = jnp.zeros(token_seg.shape[0] - 1, dtype=bool) if reset_seg is None else reset_seg[1:]

            def step(carry: tuple[jax.Array, jax.Array], inp: tuple[jax.Array, jax.Array, jax.Array]):
                alpha, acc = carry
                a_t, token_n, reset = inp
                preds = jnp.stack([alpha @ T_in[v] for v in range(n_actions)])[a_t]
                raw = preds * lik_of(token_n)
                p = jnp.sum(raw)
                alpha_next = raw / jnp.maximum(p, _TINY)
                if reset_seg is not None:
                    reset_raw = lik_of(token_n)
                    alpha_reset = reset_raw / jnp.maximum(jnp.sum(reset_raw), _TINY)
                    alpha_next = jnp.where(reset, alpha_reset, alpha_next)
                return (alpha_next, acc + alpha), None

            (alpha_last, acc), _ = jax.lax.scan(
                step,
                (alpha0, jnp.zeros_like(alpha0)),
                (act_seg[:-1], token_seg[1:], reset_tail),
            )
            return acc + alpha_last

        seg_shape = (num_splits, segment_len) + tokens.shape[1:]
        tokens_segmented = tokens.reshape(seg_shape)
        acts_segmented = acts.reshape(num_splits, segment_len)
        usage = jax.vmap(one_segment)(tokens_segmented, acts_segmented, resets)
        return jnp.sum(usage, axis=0)

    return np.asarray(usage_segments(T, token_seq, act_seq, reset_seq))


def _resolve_support(
    config: CscgSgdConfig,
    observations: Any,
    actions: Any,
    n_clones_np: np.ndarray,
    n_actions: int,
    transition_support: np.ndarray | None,
    soft: bool,
    *,
    valid_transition_mask: np.ndarray | None,
) -> np.ndarray:
    n_states = int(n_clones_np.sum())
    if transition_support is not None:
        support = np.asarray(transition_support, dtype=bool)
        expected = (n_actions, n_states, n_states)
        if support.shape != expected:
            raise ValueError(f"transition_support must have shape {expected}, got {support.shape}.")
    elif soft:
        support = np.asarray(
            build_transition_support_soft_evidence(
                sparse_transition_support=bool(config.sparse_transition_support),
                evidence=observations,
                actions=actions,
                n_actions=n_actions,
                n_clones=n_clones_np,
                active_threshold=float(config.soft_active_threshold),
                valid_transition_mask=valid_transition_mask,
            )
        )
    else:
        support = np.asarray(
            build_transition_support(
                sparse_transition_support=bool(config.sparse_transition_support),
                observations=observations,
                actions=actions,
                n_actions=n_actions,
                n_clones=n_clones_np,
                valid_transition_mask=valid_transition_mask,
            )
        )
    if not support.any(axis=-1).all():
        bad = np.argwhere(~support.any(axis=-1))[0]
        raise ValueError(
            f"transition_support has an empty (all-False) row at (action, state)={tuple(int(i) for i in bad)}; "
            "every row must allow at least one destination."
        )
    return support


def cscg_sgd(
    observations: np.ndarray | jax.Array,
    actions: np.ndarray | jax.Array,
    config: CscgSgdConfig,
    *,
    n_observations: int | None = None,
    n_actions: int | None = None,
    sequence_lengths: Sequence[int] | np.ndarray | jax.Array | None = None,
    initial_u: np.ndarray | None = None,
    transition_support: np.ndarray | None = None,
    probe_chunk_starts: np.ndarray | None = None,
    progress_callback: Callable[[CscgSgdProgress], None] | None = None,
) -> CscgSgdResult:
    """Fit a CSCG transition matrix using Adam on the forward-filter negative log likelihood.

    Pass one observation and one action per time step. The terminal action of each sequence
    is unused. Observations may be integer symbols or rows of soft evidence. For concatenated
    walks, pass sequence_lengths to keep minibatches inside episode boundaries.
    Fresh and warm starts use unit row norms and a floor on supported transitions.
    To keep a transition at zero, exclude it from transition_support.
    The returned T has shape (actions, source clones, destination clones).
    """
    t_start = time.perf_counter()
    if bool(config.restore_best_probe) and int(config.probe_every) <= 0:
        raise ValueError("restore_best_probe=True requires probe_every > 0.")
    if int(config.probe_batches) > 0 and int(config.probe_loss_window) > 0:
        raise ValueError("probe_batches and probe_loss_window are mutually exclusive.")
    if probe_chunk_starts is not None and int(config.probe_batches) <= 0:
        raise ValueError("probe_chunk_starts requires probe_batches > 0.")
    validate_sequence_pair(observations, actions)
    soft = is_soft_evidence(observations)
    if soft and int(config.probe_batches) > 0:
        raise ValueError("probe_batches > 0 currently supports hard evidence only.")

    if soft:
        evidence, evidence_width = validate_soft_evidence_host(
            observations, name="observations", n_observations=n_observations
        )
        n_obs = evidence_width
        seq_len = int(evidence.shape[0])
        obs_for_support: Any = np.asarray(evidence)
    else:
        obs_seq, inferred_obs = validate_ids(observations, name="observations", max_allowed=n_observations)
        n_obs = int(n_observations) if n_observations is not None else int(inferred_obs)
        seq_len = int(obs_seq.shape[0])
        obs_for_support = np.asarray(obs_seq)
    act_seq, inferred_actions = validate_ids(actions, name="actions", max_allowed=n_actions)
    n_act = int(n_actions) if n_actions is not None else int(inferred_actions)
    if seq_len < 2:
        raise ValueError("observations must contain at least 2 steps.")

    n_clones_np = normalize_n_clones(config.n_clones, n_obs)
    n_states = int(n_clones_np.sum())

    if sequence_lengths is None:
        chunk_len = int(min(config.chunk_len, seq_len - 1))
        sequence_layout = None
        valid_transition_mask = None
    else:
        chunk_len = int(config.chunk_len)
        sequence_layout = _prepare_sequence_layout(
            sequence_lengths,
            sequence_length=seq_len,
            chunk_len=chunk_len,
        )
        valid_transition_mask = None
        if transition_support is None and bool(config.sparse_transition_support):
            valid_transition_mask = np.ones(seq_len - 1, dtype=bool)
            valid_transition_mask[sequence_layout.offsets[1:] - 1] = False

    support_np = _resolve_support(
        config,
        obs_for_support,
        np.asarray(act_seq),
        n_clones_np,
        n_act,
        transition_support,
        soft,
        valid_transition_mask=valid_transition_mask,
    )

    batch_size = int(config.batch_size)
    sharding = _batch_sharding(batch_size) if config.data_parallel else None
    replicated = _replicated(sharding) if sharding is not None else None
    n_dev = sharding.mesh.size if sharding is not None else 1
    kernel_batch = batch_size // n_dev

    if config.learning_rate <= 0.0:
        raise ValueError("learning_rate must be positive.")
    if not 0.0 <= config.usage_reg_start_frac <= 1.0:
        raise ValueError("usage_reg_start_frac must be in [0, 1].")
    if config.init_tau <= 0.0:
        raise ValueError("init_tau must be positive.")

    key = jax.random.PRNGKey(int(config.seed))
    key, init_key = jax.random.split(key)
    u0: np.ndarray | None = None
    if initial_u is not None:
        u0 = np.asarray(initial_u, dtype=np.float32)
        if u0.shape != (n_act, n_states, n_states):
            raise ValueError(f"initial_u must have shape {(n_act, n_states, n_states)}, got {u0.shape}.")
        row_sqnorm = np.sum(np.square(u0) * support_np.astype(np.float32), axis=-1)
        bad_rows = ~(np.isfinite(row_sqnorm) & (row_sqnorm > 0.0))
        if bad_rows.any():
            idx = np.argwhere(bad_rows)[0]
            raise ValueError(
                "initial_u has a zero or non-finite L2 norm over the support at "
                f"(action, state)={tuple(int(i) for i in idx)}; every supported warm-start row "
                "must have a finite, nonzero norm."
            )

    if replicated is None:
        if u0 is not None:
            u = jnp.asarray(u0)
        else:
            k_row = float(config.init_tau) / jnp.maximum(
                jnp.sum(
                    support_np.astype(np.float32),
                    axis=-1,
                    keepdims=True,
                ),
                1.0,
            )
            gamma = jax.random.gamma(
                init_key,
                jnp.broadcast_to(
                    k_row,
                    (n_act, n_states, n_states),
                ),
                dtype=jnp.float32,
            )
            u = jnp.sqrt(gamma)
        support = jnp.asarray(support_np)
    else:
        support = jax.device_put(support_np, replicated)
        if u0 is not None:
            u = jax.device_put(u0, replicated)
        else:

            def initialize_u(
                random_key: jax.Array,
                placed_support: jax.Array,
            ) -> jax.Array:
                k_row = float(config.init_tau) / jnp.maximum(
                    jnp.sum(
                        placed_support.astype(jnp.float32),
                        axis=-1,
                        keepdims=True,
                    ),
                    1.0,
                )
                gamma = jax.random.gamma(
                    random_key,
                    jnp.broadcast_to(
                        k_row,
                        (n_act, n_states, n_states),
                    ),
                    dtype=jnp.float32,
                )
                return jnp.sqrt(gamma)

            u = jax.jit(initialize_u, out_shardings=replicated)(
                init_key,
                support,
            )

    u = u * support.astype(u.dtype)
    u = _floor_u(_renorm(u, support), support)
    usage_reg = float(config.usage_reg)
    usage_reg_start = int(float(config.usage_reg_start_frac) * int(config.n_steps))
    do_renorm = bool(config.renorm)
    remat = bool(config.remat)
    probe_obs: Any = np.asarray(evidence) if soft else np.asarray(obs_seq)
    probe_actions = np.asarray(act_seq)

    peak_lr = float(config.learning_rate) / 4.0
    if config.schedule == "cosine":
        schedule: optax.Schedule = optax.cosine_decay_schedule(peak_lr, max(int(config.n_steps), 1))
    else:
        schedule = optax.constant_schedule(peak_lr)
    optimizer = optax.adam(schedule)
    opt_state = optimizer.init(u)
    if replicated is not None:
        opt_state = jax.device_put(opt_state, replicated)

    evidence_shard_mode = soft and sharding is not None
    sharded_sequence_layout: _ShardedSequenceLayout | None = None
    local_start_limit = 0
    step_data: tuple[jax.Array, ...]
    if evidence_shard_mode:
        assert sharding is not None
        n_dev_rows = sharding.mesh.size
        pad_rows = (-seq_len) % n_dev_rows
        local_len = (seq_len + pad_rows) // n_dev_rows
        ev_host = np.asarray(evidence)
        act_host = probe_actions.astype(np.int32, copy=False)
        if sequence_layout is None:
            local_start_limit = local_len - chunk_len - pad_rows
            if local_start_limit < 1:
                raise ValueError(
                    f"sharded soft evidence needs local_len > chunk_len + pad_rows per device shard; "
                    f"got local_len={local_len}, chunk_len={chunk_len}, pad_rows={pad_rows}."
                )
            if pad_rows:
                ev_host = np.pad(ev_host, ((0, pad_rows), (0, 0)))
                act_host = np.pad(act_host, (0, pad_rows))
            step_data = (jax.device_put(ev_host, sharding), jax.device_put(act_host, sharding))
        else:
            sharded_sequence_layout = _prepare_sharded_sequence_layout(
                sequence_layout,
                local_length=local_len,
                n_devices=n_dev_rows,
            )
            step_data = (
                _device_put_forward_halo_blocks(
                    ev_host,
                    sequence_length=seq_len,
                    local_length=local_len,
                    halo_length=chunk_len,
                    sharding=sharding,
                ),
                _device_put_forward_halo_blocks(
                    act_host,
                    sequence_length=seq_len,
                    local_length=local_len,
                    halo_length=chunk_len,
                    sharding=sharding,
                ),
            )
    elif soft:
        step_data = (jnp.asarray(evidence, dtype=jnp.float32), jnp.asarray(act_seq))
    else:
        step_data = ()

    def _build_train_step(ureg: float):
        chunk_loss: Callable[..., tuple[jax.Array, jax.Array]]
        usage_axis_name = "b" if sharding is not None else None
        if soft:
            chunk_loss = _make_soft_chunk_loss(
                n_clones_np,
                n_act,
                chunk_len,
                kernel_batch,
                ureg,
                remat,
                usage_axis_name=usage_axis_name,
                device_weights=(None if sharded_sequence_layout is None else sharded_sequence_layout.device_weights),
            )
        else:
            chunk_loss = _make_hard_chunk_loss(
                n_clones_np,
                n_states,
                jnp.asarray(obs_seq),
                jnp.asarray(act_seq),
                chunk_len,
                kernel_batch,
                ureg,
                remat,
                usage_axis_name=usage_axis_name,
            )

        def loss_fn(u_in: jax.Array, chunk_starts: jax.Array, *data: jax.Array):
            return chunk_loss(transition_matrix_from_u(u_in, support), chunk_starts, *data)

        value_and_grad_fn: Callable[..., tuple[jax.Array, jax.Array]]
        if evidence_shard_mode:
            assert sharding is not None

            def _local_shard_value_and_grad(
                u_in: jax.Array,
                step_key: jax.Array,
                evidence_local: jax.Array,
                actions_local: jax.Array,
            ):
                device_index = jax.lax.axis_index("b")
                dev_key = jax.random.fold_in(step_key, device_index)
                if sharded_sequence_layout is None:
                    starts = jax.random.randint(
                        dev_key,
                        (kernel_batch,),
                        0,
                        local_start_limit,
                    )
                else:
                    starts = _sample_sharded_sequence_chunk_starts(
                        dev_key,
                        kernel_batch,
                        sharded_sequence_layout,
                        device_index,
                    )
                (_, nll), grads = jax.value_and_grad(loss_fn, has_aux=True)(
                    u_in,
                    starts,
                    evidence_local,
                    actions_local,
                )
                return jax.lax.pmean(nll, "b"), jax.lax.pmean(grads, "b")

            replicated = jax.sharding.PartitionSpec()
            batch_spec = jax.sharding.PartitionSpec("b")
            value_and_grad_fn = jax.shard_map(
                _local_shard_value_and_grad,
                mesh=sharding.mesh,
                in_specs=(replicated, replicated, batch_spec, batch_spec),
                out_specs=(replicated, replicated),
                check_vma=False,
            )
        elif sharding is not None:

            def _local_value_and_grad(u_in: jax.Array, starts: jax.Array, *data: jax.Array):
                (_, nll), grads = jax.value_and_grad(loss_fn, has_aux=True)(u_in, starts, *data)
                return jax.lax.pmean(nll, "b"), jax.lax.pmean(grads, "b")

            replicated = jax.sharding.PartitionSpec()
            value_and_grad_fn = jax.shard_map(
                _local_value_and_grad,
                mesh=sharding.mesh,
                in_specs=(replicated, jax.sharding.PartitionSpec("b")),
                out_specs=(replicated, replicated),
                check_vma=False,
            )
        else:
            _vg = jax.value_and_grad(loss_fn, has_aux=True)

            def _single_value_and_grad(u_in: jax.Array, starts: jax.Array, *data: jax.Array):
                (_, nll), grads = _vg(u_in, starts, *data)
                return nll, grads

            value_and_grad_fn = _single_value_and_grad

        @jax.jit
        def train_step(u_in: jax.Array, opt_state_in: Any, step_key: jax.Array, *data: jax.Array):
            if evidence_shard_mode:
                nll, grads = value_and_grad_fn(u_in, step_key, *data)
            else:
                if sequence_layout is None:
                    chunk_starts = jax.random.randint(
                        step_key,
                        (batch_size,),
                        0,
                        seq_len - chunk_len,
                    )
                else:
                    chunk_starts = _sample_sequence_chunk_starts(
                        step_key,
                        batch_size,
                        sequence_layout,
                    )
                if sharding is not None:
                    chunk_starts = jax.lax.with_sharding_constraint(chunk_starts, sharding)
                nll, grads = value_and_grad_fn(u_in, chunk_starts, *data)
            updates, opt_state_out = optimizer.update(grads, opt_state_in, u_in)
            u_out = cast(jax.Array, optax.apply_updates(u_in, updates))
            numerical_health = jnp.stack(
                [
                    jnp.isfinite(nll),
                    jnp.all(jnp.isfinite(grads)),
                    jnp.all(jnp.isfinite(u_out)),
                    jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(opt_state_out)])),
                ]
            )
            if do_renorm:
                u_out = _renorm(u_out, support)
            u_out = _floor_u(u_out, support)
            return u_out, opt_state_out, nll, numerical_health

        return train_step

    train_step = _build_train_step(usage_reg)
    train_step_warm = _build_train_step(0.0) if (usage_reg > 0.0 and usage_reg_start > 0) else None

    chunk_probe_starts: list[jax.Array] = []
    chunk_probe_fn: Callable[[jax.Array, jax.Array], jax.Array] | None = None
    if int(config.probe_batches) > 0:
        validation_loss = _make_hard_chunk_loss(
            n_clones_np,
            n_states,
            jnp.asarray(obs_seq),
            jnp.asarray(act_seq),
            chunk_len,
            batch_size,
            0.0,
            remat,
            usage_axis_name=None,
        )

        @jax.jit
        def _chunk_probe(u_in: jax.Array, starts: jax.Array) -> jax.Array:
            _, nll = validation_loss(transition_matrix_from_u(u_in, support), starts)
            return nll

        chunk_probe_fn = _chunk_probe
        if probe_chunk_starts is not None:
            fixed_starts = np.asarray(probe_chunk_starts, dtype=np.int64)
            expected_shape = (int(config.probe_batches), batch_size)
            if fixed_starts.shape != expected_shape:
                raise ValueError(f"probe_chunk_starts must have shape {expected_shape}, got {fixed_starts.shape}.")
            if np.any(fixed_starts < 0) or np.any(fixed_starts + chunk_len >= seq_len):
                raise ValueError("probe_chunk_starts contains an out-of-range chunk start.")
            if sequence_layout is not None:
                sequence_ends = sequence_layout.offsets + np.asarray(sequence_lengths, dtype=np.int64)
                owners = np.searchsorted(sequence_ends, fixed_starts, side="right")
                if np.any(fixed_starts + chunk_len >= sequence_ends[owners]):
                    raise ValueError("probe_chunk_starts contains a chunk that crosses a sequence boundary.")
            chunk_probe_starts.extend(jnp.asarray(row) for row in fixed_starts)
        else:
            for batch_i in range(int(config.probe_batches)):
                probe_key = jax.random.fold_in(jax.random.PRNGKey(int(config.seed) + 1_000_003), batch_i)
                if sequence_layout is None:
                    starts = jax.random.randint(probe_key, (batch_size,), 0, seq_len - chunk_len)
                else:
                    starts = _sample_sequence_chunk_starts(probe_key, batch_size, sequence_layout)
                chunk_probe_starts.append(starts)

    probe_splits = int(config.probe_num_splits) if config.probe_num_splits > 0 else _auto_probe_splits(seq_len)
    diagnostic_sequence_starts: np.ndarray | None = None
    if sequence_layout is not None:
        sequence_start_mask = np.zeros(seq_len, dtype=bool)
        sequence_start_mask[sequence_layout.offsets] = True
        diagnostic_sequence_starts = sequence_start_mask

    def train_bps(T: np.ndarray | jax.Array) -> float:
        bps = eval_bps(
            T,
            probe_obs,
            probe_actions,
            n_clones=n_clones_np,
            num_splits=probe_splits,
            sequence_starts=diagnostic_sequence_starts,
        )
        return float(np.mean(bps))

    def train_usage(T: np.ndarray | jax.Array) -> np.ndarray:
        return filter_usage(
            T,
            probe_obs,
            probe_actions,
            n_clones=n_clones_np,
            num_splits=probe_splits,
            sequence_starts=diagnostic_sequence_starts,
        )

    def probe(u_in: jax.Array) -> float:
        if chunk_probe_fn is not None:
            return float(np.mean([float(chunk_probe_fn(u_in, starts)) for starts in chunk_probe_starts]))
        return train_bps(transition_matrix_from_u(u_in, support))

    train_bps_history: list[float] = []
    probe_iterations: list[int] = []
    best_probe_iteration: int | None = None
    best_probe_bps: float | None = None
    best_u_host: np.ndarray | None = None

    def record_probe(iteration: int, value: float, u_in: jax.Array) -> None:
        nonlocal best_probe_iteration, best_probe_bps, best_u_host
        train_bps_history.append(value)
        probe_iterations.append(iteration)
        if np.isfinite(value) and (best_probe_bps is None or value < best_probe_bps):
            best_probe_iteration = iteration
            best_probe_bps = value
            if bool(config.restore_best_probe):
                best_u_host = np.asarray(jax.device_get(u_in), dtype=np.float32)

    loss_devices: list[jax.Array] = []
    last_loss = float("nan")
    t_last = time.perf_counter()
    if config.probe_every > 0 and int(config.n_steps) > 0 and int(config.probe_loss_window) == 0:
        record_probe(0, probe(u), u)
        if progress_callback is not None:
            progress_callback(
                CscgSgdProgress(
                    iteration=0,
                    iteration_elapsed_s=0.0,
                    train_loss_bps=float("nan"),
                    train_bps=train_bps_history[-1],
                )
            )
    for step_i in range(1, int(config.n_steps) + 1):
        step_fn = train_step_warm if (train_step_warm is not None and step_i <= usage_reg_start) else train_step
        u, opt_state, nll, numerical_health = step_fn(u, opt_state, jax.random.fold_in(key, step_i), *step_data)
        healthy = np.asarray(numerical_health)
        if not healthy.all():
            failed = [
                name
                for name, valid in zip(
                    ("loss", "gradient", "parameters before row normalization", "Adam state"), healthy, strict=True
                )
                if not valid
            ]
            raise FloatingPointError(
                f"CSCG update {step_i} produced nonfinite {', '.join(failed)}; "
                "training stopped rather than accepting a row-normalization fallback."
            )
        loss_devices.append(nll)
        is_last = step_i == int(config.n_steps)
        probed = config.probe_every > 0 and (step_i % int(config.probe_every) == 0 or is_last)
        verbose = int(config.verbose_every) > 0 and (step_i % int(config.verbose_every) == 0 or is_last)
        if not (probed or verbose):
            continue
        last_loss = float(nll)
        probe_bps: float | None = None
        if probed:
            if int(config.probe_loss_window) > 0:
                window = min(int(config.probe_loss_window), len(loss_devices))
                probe_bps = float(jnp.mean(jnp.stack(loss_devices[-window:])))
            else:
                probe_bps = probe(u)
            record_probe(step_i, probe_bps, u)
        if progress_callback is not None and (verbose or probed):
            now = time.perf_counter()
            progress_callback(
                CscgSgdProgress(
                    iteration=step_i,
                    iteration_elapsed_s=now - t_last,
                    train_loss_bps=last_loss,
                    train_bps=probe_bps,
                )
            )
            t_last = now

    if loss_devices:
        train_loss_history = [float(x) for x in np.asarray(jax.device_get(jnp.stack(loss_devices)))]
    else:
        train_loss_history = []
    train_loss_iterations = list(range(len(train_loss_history)))

    restored_best_probe = bool(config.restore_best_probe and best_u_host is not None)
    if restored_best_probe:
        del opt_state
        del loss_devices
        del u
        gc.collect()
        u = jax.device_put(best_u_host)

    T_final = np.asarray(transition_matrix_from_u(u, support))
    if int(config.n_steps) == 0:
        record_probe(0, train_bps(T_final), u)

    if bool(config.compute_usage):
        usage = train_usage(T_final)
        active_states = int(np.sum(usage > float(config.active_state_threshold)))
    else:
        usage = np.zeros(n_states, dtype=np.float32)
        active_states = 0
    elapsed = time.perf_counter() - t_start

    return CscgSgdResult(
        T=T_final,
        u=np.asarray(u),
        transition_support=np.asarray(support_np),
        n_clones=n_clones_np,
        train_bps_history=train_bps_history,
        probe_iterations=probe_iterations,
        best_probe_iteration=best_probe_iteration,
        best_probe_bps=best_probe_bps,
        restored_best_probe=restored_best_probe,
        train_loss_history=train_loss_history,
        train_loss_iterations=train_loss_iterations,
        usage=usage,
        active_states=active_states,
        elapsed=elapsed,
    )
