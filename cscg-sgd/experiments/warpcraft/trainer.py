"""The study's CSCG SGD trainer: the CSCG library's training loop with two coordinate systems and exact resume."""
from __future__ import annotations

import gc
import time
from collections.abc import Sequence
from typing import Any, Callable, Literal, cast

import jax
import jax.numpy as jnp
import numpy as np
import optax
from algorithms.cscg.cscg_sgd import (
    _TINY,
    CscgSgdConfig,
    CscgSgdProgress,
    CscgSgdResult,
    _auto_probe_splits,
    _batch_sharding,
    _device_put_forward_halo_blocks,
    _make_hard_chunk_loss,
    _make_soft_chunk_loss,
    _prepare_sequence_layout,
    _prepare_sharded_sequence_layout,
    _renorm,
    _replicated,
    _resolve_support,
    _sample_sequence_chunk_starts,
    _sample_sharded_sequence_chunk_starts,
    _ShardedSequenceLayout,
    filter_usage,
    transition_matrix_from_u,
)
from algorithms.cscg.cscg_shared import (
    eval_bps,
    is_soft_evidence,
    normalize_n_clones,
    validate_ids,
    validate_sequence_pair,
    validate_soft_evidence_host,
)

RADIUS = 2.0   # square-root rows on the sphere |u| = 2, isometric to the simplex with the Fisher-Rao metric


def transition_matrix_from_logits(logits: jax.Array, transition_support: jax.Array) -> jax.Array:
    """Softmax over each row's support."""
    mask = transition_support.astype(logits.dtype)
    masked = logits * mask - (1.0 - mask) * jnp.finfo(logits.dtype).max
    return jax.nn.softmax(masked, axis=-1)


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
    checkpoint_callback: Callable[[dict[str, Any]], None] | None = None,
    resume_checkpoint: dict[str, Any] | None = None,
    parameterization: Literal["square", "softmax"] = "square",
    initial_logits: np.ndarray | None = None,
) -> CscgSgdResult:
    """Fit a CSCG transition matrix by Adam on the forward-filter NLL."""
    t_start = time.perf_counter()
    if parameterization not in ("square", "softmax"):
        raise ValueError("Unknown transition parameterization")
    if initial_logits is not None and (parameterization != "softmax" or initial_u is not None):
        raise ValueError("initial_logits requires softmax and cannot accompany initial_u")
    transition = transition_matrix_from_u if parameterization == "square" else transition_matrix_from_logits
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
            # Row-wise T(0) ~ Dirichlet(init_tau / K_row) over the support:
            # iid Gamma(k) entries with u = sqrt(g) give exactly Dirichlet
            # rows after the model's own square-and-normalize.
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
            u = jnp.sqrt(jnp.maximum(gamma, _TINY))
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
                return jnp.sqrt(jnp.maximum(gamma, _TINY))

            u = jax.jit(initialize_u, out_shardings=replicated)(
                init_key,
                support,
            )

    u = u * support.astype(u.dtype)
    if parameterization == "square":
        u = RADIUS * _renorm(u, support)
    elif initial_logits is None:
        u = jnp.where(support, 2.0 * jnp.log(jnp.maximum(jnp.abs(u), np.sqrt(_TINY))), 0.0)
    else:
        logits = np.asarray(initial_logits, np.float32)
        if logits.shape != u.shape or not np.isfinite(logits).all():
            raise ValueError("initial_logits must have the model shape and be finite")
        u = jax.device_put(logits, replicated) if replicated is not None else jnp.asarray(logits)
        u = jnp.where(support, u, 0.0)
    usage_reg = float(config.usage_reg)
    usage_reg_start = int(float(config.usage_reg_start_frac) * int(config.n_steps))
    do_renorm = bool(config.renorm) and parameterization == "square"
    remat = bool(config.remat)
    probe_obs: Any = np.asarray(evidence) if soft else np.asarray(obs_seq)
    probe_actions = np.asarray(act_seq)

    peak_lr = float(config.learning_rate)
    if config.schedule == "cosine":
        schedule: optax.Schedule = optax.cosine_decay_schedule(peak_lr, max(int(config.n_steps), 1))
    else:
        schedule = optax.constant_schedule(peak_lr)
    optimizer = optax.adam(schedule)
    opt_state = optimizer.init(u)
    start_iteration = 0
    previous_losses: list[float] = []
    if resume_checkpoint is not None:
        if config.probe_every or config.restore_best_probe:
            raise ValueError("Checkpoint resume currently requires probes and restore_best_probe disabled")
        start_iteration = int(resume_checkpoint['iteration'])
        if not 0 <= start_iteration <= int(config.n_steps):
            raise ValueError("Checkpoint iteration is outside the configured schedule")
        np.testing.assert_array_equal(resume_checkpoint['key'], np.asarray(key))
        restored_u = np.asarray(resume_checkpoint['u'])
        if restored_u.shape != u.shape:
            raise ValueError("Checkpoint parameter shape differs from the configured model")
        if not np.isfinite(restored_u).all():
            raise ValueError("Checkpoint contains nonfinite parameters")
        u = jax.device_put(restored_u, replicated) if replicated is not None else jnp.asarray(restored_u)
        leaves = resume_checkpoint['optimizer_leaves']
        template_leaves, structure = jax.tree.flatten(opt_state)
        if len(leaves) != len(template_leaves):
            raise ValueError("Checkpoint optimizer structure differs")
        for saved_leaf, template_leaf in zip(leaves, template_leaves):
            if np.asarray(saved_leaf).shape != template_leaf.shape:
                raise ValueError("Checkpoint optimizer leaf shape differs")
            if not np.isfinite(saved_leaf).all():
                raise ValueError("Checkpoint contains nonfinite Adam state")
        opt_state = jax.tree.unflatten(structure, [jnp.asarray(x) for x in leaves])
        previous_losses = list(map(float, resume_checkpoint['losses']))
        if len(previous_losses) != start_iteration:
            raise ValueError("Checkpoint loss count differs from its iteration")
    if replicated is not None:
        opt_state = jax.device_put(opt_state, replicated)

    # Under data parallelism the soft corpus is ROW-SHARDED (~N/n_dev rows
    # each). Explicit multi-sequence inputs add one forward ``chunk_len`` halo
    # per shard so every valid global start can be evaluated by its owning
    # device without per-step routing.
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
            return chunk_loss(transition(u_in, support), chunk_starts, *data)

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
            numerical_health = jnp.stack([
                jnp.isfinite(nll),
                jnp.all(jnp.isfinite(grads)),
                jnp.all(jnp.isfinite(u_out)),
                jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(opt_state_out)])),
            ])
            if do_renorm:
                u_out = RADIUS * _renorm(u_out, support)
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
            _, nll = validation_loss(transition(u_in, support), starts)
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
        return train_bps(transition(u_in, support))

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

    loss_devices: list[jax.Array] = [jnp.asarray(x) for x in previous_losses]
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
    def sampled_starts(step_key: jax.Array) -> jax.Array:
        if evidence_shard_mode:
            starts = []
            for device_index in range(n_dev):
                device_key = jax.random.fold_in(step_key, device_index)
                if sharded_sequence_layout is None:
                    local = jax.random.randint(device_key, (kernel_batch,), 0, local_start_limit)
                else:
                    local = _sample_sharded_sequence_chunk_starts(
                        device_key, kernel_batch, sharded_sequence_layout, jnp.asarray(device_index))
                starts.append(local + device_index * local_len)
            return jnp.concatenate(starts)
        if sequence_layout is None:
            return jax.random.randint(step_key, (batch_size,), 0, seq_len - chunk_len)
        return _sample_sequence_chunk_starts(step_key, batch_size, sequence_layout)

    sampled_starts_jit = jax.jit(sampled_starts) if checkpoint_callback is not None else None
    if checkpoint_callback is not None:
        checkpoint_callback({'iteration': start_iteration, 'u': u, 'opt_state': opt_state,
            'key': key, 'support': support, 'n_clones': n_clones_np,
            'batch_starts': None, 'nll': None, 'devices': n_dev})
    for step_i in range(start_iteration + 1, int(config.n_steps) + 1):
        step_fn = train_step_warm if (train_step_warm is not None and step_i <= usage_reg_start) else train_step
        u, opt_state, nll, numerical_health = step_fn(u, opt_state, jax.random.fold_in(key, step_i), *step_data)
        healthy = np.asarray(numerical_health)
        if not healthy.all():
            failed = [name for name, valid in zip(
                ("loss", "gradient", "parameters before row normalization", "Adam state"), healthy, strict=True
            ) if not valid]
            raise FloatingPointError(
                f"CSCG update {step_i} produced nonfinite {', '.join(failed)}; "
                "training stopped rather than accepting a row-normalization fallback."
            )
        loss_devices.append(nll)
        if checkpoint_callback is not None:
            assert sampled_starts_jit is not None
            checkpoint_callback({'iteration': step_i, 'u': u, 'opt_state': opt_state,
                'key': key, 'support': support, 'n_clones': n_clones_np,
                'batch_starts': sampled_starts_jit(jax.random.fold_in(key, step_i)),
                'nll': nll, 'devices': n_dev})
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

    T_final = np.asarray(transition(u, support))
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
