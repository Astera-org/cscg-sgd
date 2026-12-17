"""Collect discrete walks on CUDA and combine GPU shards in walk order."""

from __future__ import annotations

import math
import multiprocessing
import os
import shutil
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import cast

import numpy as np
import numpy.typing as npt

from .collect_walks import WalkPlan, precompute_walks
from .config import DynamicsConfig, TrainDataConfig
from .env_adapter import (
    BatchedMemoryMazeHandle,
    discrete_forward_stride,
    step_control_worlds,
    validate_controller_dynamics,
    validate_level,
)
from .levels import BenchmarkLevel, cell_center


@dataclass(frozen=True, eq=False)
class TrainingData:
    """Frames and poses precede each action. Odometry describes the resulting motion.

    Poses are used to select prompts and analyze the graph. They are withheld from the learner.
    """

    frames: npt.NDArray[np.uint8]
    """First-person views, uint8 of shape (T, H, W, 3)."""
    poses: npt.NDArray[np.float32]
    """Ground-truth agent poses ``[x, y, z, yaw]``, float32 of shape (T, 4)."""
    actions: npt.NDArray[np.int32]
    """Discrete action ids (0/1/2), int32 of shape (T,)."""
    v_fwd: npt.NDArray[np.float32]
    """Realized forward displacement in metres, float32 of shape (T,)."""
    v_turn: npt.NDArray[np.float32]
    """Realized yaw change in radians, float32 of shape (T,)."""
    step: npt.NDArray[np.int32]
    """Within-walk step index, int32 of shape (T,)."""
    walk_ids: npt.NDArray[np.int32]
    """Id of the walk each step belongs to, int32 of shape (T,)."""
    controls: npt.NDArray[np.float32] | None = None
    """Optional nominal controls ``[v_forward, v_turn]``, float32 ``(T, 2)``."""

    def __post_init__(self) -> None:
        lengths = {
            len(self.frames),
            len(self.poses),
            len(self.actions),
            len(self.v_fwd),
            len(self.v_turn),
            len(self.step),
            len(self.walk_ids),
        }
        if len(lengths) != 1:
            raise ValueError(f"TrainingData arrays must share the leading axis, got lengths {lengths}.")
        if self.controls is not None and self.controls.shape != (len(self.frames), 2):
            raise ValueError(
                f"TrainingData.controls must have shape ({len(self.frames)}, 2), got {self.controls.shape}."
            )

    def __len__(self) -> int:
        return len(self.frames)


def _apply_odometry_noise(data: TrainingData, train: TrainDataConfig) -> TrainingData:
    """Add independent forward and turn noise after collecting the walks."""
    if train.v_fwd_noise_std <= 0.0 and train.v_turn_noise_std <= 0.0:
        return data
    fwd_seq, turn_seq = np.random.SeedSequence(train.noise_seed).spawn(2)
    fwd_rng = np.random.default_rng(fwd_seq)
    turn_rng = np.random.default_rng(turn_seq)
    v_fwd, v_turn = data.v_fwd, data.v_turn
    if train.v_fwd_noise_std > 0.0:
        v_fwd = (v_fwd + fwd_rng.normal(0.0, train.v_fwd_noise_std, size=v_fwd.shape)).astype(np.float32)
    if train.v_turn_noise_std > 0.0:
        v_turn = (v_turn + turn_rng.normal(0.0, train.v_turn_noise_std, size=v_turn.shape)).astype(np.float32)
    return replace(data, v_fwd=v_fwd, v_turn=v_turn)


GPU_FRAMES_BUDGET_BYTES: int = 16 * 1024**3

PINNED_STAGING_BYTES: int = 1 * 1024**3


def _batched_odometry(
    prev_pos: npt.NDArray[np.float32],
    prev_yaw: npt.NDArray[np.float32],
    curr_pos: npt.NDArray[np.float32],
    curr_yaw: npt.NDArray[np.float32],
    *,
    forward_yaw: npt.NDArray[np.float32] | None = None,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Realized ``(v_fwd, v_turn)`` for a batch of world transitions.

    Mirrors ``simulate._odometry`` but vectorised over the batch.
    """
    delta_pos = curr_pos - prev_pos
    dx = delta_pos[:, 0]
    dy = delta_pos[:, 1]
    projection_yaw = prev_yaw if forward_yaw is None else forward_yaw
    v_fwd = dx * np.sin(projection_yaw) + dy * np.cos(projection_yaw)
    delta = curr_yaw - prev_yaw
    v_turn = np.arctan2(np.sin(delta), np.cos(delta)).astype(np.float32)
    return (v_fwd.astype(np.float32), v_turn)


def _read_pos_np(env: BatchedMemoryMazeHandle, k: int) -> npt.NDArray[np.float32]:
    """Read ``player.pos[:k]`` to a ``(k, 3)`` float32 numpy array."""
    raw = env.player.pos[0:k].cpu().numpy()
    return np.asarray(raw, dtype=np.float32)


def _read_yaw_np(env: BatchedMemoryMazeHandle, k: int) -> npt.NDArray[np.float32]:
    """Read ``player.yaw[:k]`` to a ``(k,)`` float32 numpy array."""
    raw = env.player.yaw[0:k].cpu().numpy()
    return np.asarray(raw, dtype=np.float32)


def _cuda_free_bytes(dev: object) -> int:
    """Free device memory in bytes (typed wrapper around ``torch.cuda.mem_get_info``)."""
    import torch

    info = cast("tuple[int, int]", torch.cuda.mem_get_info(dev))  # type: ignore[arg-type]
    return info[0]


def collect_single_gpu(
    level: BenchmarkLevel,
    dynamics: DynamicsConfig,
    train: TrainDataConfig,
    walk_plan: WalkPlan,
    *,
    gpu_id: int = 0,
    worlds_per_batch: int = 4096,
    walk_ids: Sequence[int] | None = None,
    bank_path: str | None,
    env_id: str,
    shared_episode: bool = True,
    frames_out: tuple[str, int] | None = None,
) -> TrainingData:
    """Write every walk in this shard to RAM or a slice of the shared frame array."""
    import torch

    from warpcraft.engine.contracts import RenderDirtyState

    from .env_adapter import create_benchmark_world

    all_walk_ids: list[int]
    if walk_ids is None:
        all_walk_ids = list(range(len(walk_plan.start_cells)))
    else:
        all_walk_ids = list(walk_ids)
    n_walks = len(all_walk_ids)
    if n_walks == 0:
        raise ValueError("walk_ids is empty — nothing to collect.")
    validate_controller_dynamics(dynamics)
    validate_level(level)
    if dynamics.bump_sense or dynamics.whisker_range is not None:
        raise ValueError("The study uses visual observations and odometry only.")
    selected_actions = walk_plan.action_matrix[all_walk_ids]
    selected_controls = walk_plan.control_matrix[all_walk_ids]
    if selected_controls.shape != (*selected_actions.shape, 2):
        raise ValueError(
            f"WalkPlan controls must have shape {(*selected_actions.shape, 2)}, got {selected_controls.shape}."
        )
    if not bool(np.all(np.isin(selected_actions, (0, 1, 2)))):
        raise ValueError("WarpCraft WalkPlan actions must stay categorical 0/1/2.")
    if not bool(np.all(np.isfinite(selected_controls))):
        raise ValueError("WarpCraft WalkPlan controls must be finite.")
    if bool(np.any(selected_controls[..., 0] < 0.0)):
        raise ValueError("WarpCraft forward controls must be nonnegative.")
    discrete_stride = discrete_forward_stride(dynamics)
    expected = np.zeros_like(selected_controls)
    expected[..., 0] = np.where(selected_actions == 0, discrete_stride, 0.0)
    turn = np.float32(math.radians(float(dynamics.turn_angle_deg)))
    expected[..., 1] = np.where(selected_actions == 1, -turn, np.where(selected_actions == 2, turn, 0.0))
    if not bool(np.array_equal(selected_controls, expected)):
        raise ValueError("Discrete WalkPlan controls must be the canonical forward_stride/turn_angle mapping.")
    render_width = int(dynamics.render_width)
    render_height = int(dynamics.render_height)
    steps = int(train.steps_per_walk)
    T = n_walks * steps
    H, W = (render_height, render_width)
    if frames_out is not None:
        shared_path, row_offset = frames_out
        byte_offset = row_offset * H * W * 3
        frames_buf = np.memmap(
            shared_path, dtype=np.uint8, mode="r+", shape=(n_walks, steps, H, W, 3), offset=byte_offset
        )
    else:
        frames_buf = np.empty((n_walks, steps, H, W, 3), dtype=np.uint8)
    poses_out = np.empty((T, 4), dtype=np.float32)
    actions_out = np.empty((T,), dtype=np.int32)
    v_fwd_out = np.empty((T,), dtype=np.float32)
    v_turn_out = np.empty((T,), dtype=np.float32)
    step_out = np.empty((T,), dtype=np.int32)
    walk_ids_out = np.empty((T,), dtype=np.int32)
    controls_out = np.empty((T, 2), dtype=np.float32)
    actual_batch = min(worlds_per_batch, n_walks)
    t_env0 = time.perf_counter()
    environment = create_benchmark_world(
        env_id,
        dynamics,
        bank_path=bank_path,
        num_worlds=actual_batch,
        gpu_id=gpu_id,
        exec_mode=1,
        shared_episode=shared_episode,
    )
    env: BatchedMemoryMazeHandle = environment
    env_create_s = time.perf_counter() - t_env0
    dev: object = env.torch_device
    _RENDER_INVALID = int(RenderDirtyState.VISUALS_INVALIDATED)
    frame_step_bytes = H * W * 3
    accum_budget = min(GPU_FRAMES_BUDGET_BYTES, int(_cuda_free_bytes(dev) * 0.8))
    chunk_steps = min(
        steps,
        max(1, accum_budget // (actual_batch * frame_step_bytes)),
        max(1, PINNED_STAGING_BYTES // frame_step_bytes),
    )
    gpu_frames: object = torch.empty((actual_batch, chunk_steps, H, W, 3), dtype=torch.uint8, device=dev)
    staging_bytes = min(PINNED_STAGING_BYTES, actual_batch * chunk_steps * frame_step_bytes)
    staging: object = torch.empty((staging_bytes,), dtype=torch.uint8, pin_memory=True)
    frame_copy_s = 0.0

    def _flush_frames(k: int, n_steps: int, dst: npt.NDArray[np.uint8]) -> None:
        """Copy groups of walks through a fixed-size pinned buffer."""
        nonlocal frame_copy_s
        t_flush0 = time.perf_counter()
        row_bytes = n_steps * frame_step_bytes
        rows_per_copy = max(1, staging_bytes // row_bytes)
        i = 0
        while i < k:
            j = min(k, i + rows_per_copy)
            stage = staging[: (j - i) * row_bytes].view(j - i, n_steps, H, W, 3)
            stage.copy_(gpu_frames[i:j, :n_steps], non_blocking=False)
            dst[i:j] = stage.numpy()
            i = j
        frame_copy_s += time.perf_counter() - t_flush0

    total_logical_commands = 0
    t0_global = time.perf_counter()
    try:
        walk_offset = 0
        while walk_offset < n_walks:
            k = min(actual_batch, n_walks - walk_offset)
            batch_walk_ids = all_walk_ids[walk_offset : walk_offset + k]
            pos_np = np.empty((k, 3), dtype=np.float32)
            yaw_np = np.empty((k,), dtype=np.float32)
            for local_idx, wid in enumerate(batch_walk_ids):
                cx, cy, cz = cell_center(level, walk_plan.start_cells[wid])
                pos_np[local_idx] = [cx, cy, cz]
                yaw_np[local_idx] = walk_plan.start_yaws[wid]
            pos_t = torch.from_numpy(pos_np).to(dev)
            yaw_t = torch.from_numpy(yaw_np).to(dev)
            noise_identity_t = torch.tensor(batch_walk_ids, dtype=torch.int32, device=dev)
            indices_k = torch.arange(k, dtype=torch.long, device=dev)
            env.player.pos[0:k] = pos_t
            env.player.vel[0:k].zero_()
            env.player.yaw_vel[0:k].zero_()
            env.player.yaw[0:k] = yaw_t
            env.player.noise_identity[0:k] = noise_identity_t
            env.player.step_count[0:k] = 0
            env.episode.render_dirty.index_fill_(0, indices_k, _RENDER_INVALID)
            env.render(force=True)
            prev_pos: npt.NDArray[np.float32] = _read_pos_np(env, k).copy()
            prev_yaw: npt.NDArray[np.float32] = _read_yaw_np(env, k).copy()
            sub_poses = np.empty((k, steps, 4), dtype=np.float32)
            sub_v_fwd = np.empty((k, steps), dtype=np.float32)
            sub_v_turn = np.empty((k, steps), dtype=np.float32)
            batch_actions = walk_plan.action_matrix[batch_walk_ids, :]
            batch_controls = walk_plan.control_matrix[batch_walk_ids, :]
            device_control_steps = torch.from_numpy(
                np.ascontiguousarray(np.transpose(batch_controls, (1, 0, 2)), dtype=np.float64)
            ).to(dev)
            chunk_start = 0
            for t in range(steps):
                sub_poses[:, t, :3] = prev_pos
                sub_poses[:, t, 3] = prev_yaw

                gpu_frames[0:k, t - chunk_start] = env.frame.rgba[0:k, :, :, :3]
                torch.cuda.synchronize(dev)
                if t - chunk_start + 1 == chunk_steps or t + 1 == steps:
                    n_flush = t - chunk_start + 1
                    _flush_frames(k, n_flush, frames_buf[walk_offset : walk_offset + k, chunk_start : t + 1])
                    chunk_start = t + 1
                control_col = batch_controls[:, t]
                control_result = step_control_worlds(
                    env,
                    control_col,
                    level,
                    dynamics,
                    capture_trace=False,
                    capture_command_yaws=False,
                    device_controls=device_control_steps[t],
                )
                command_yaw = control_result.command_yaws
                env.render()
                total_logical_commands += k
                curr_pos: npt.NDArray[np.float32] = _read_pos_np(env, k)
                curr_yaw: npt.NDArray[np.float32] = _read_yaw_np(env, k)
                sub_v_fwd[:, t], sub_v_turn[:, t] = _batched_odometry(
                    prev_pos,
                    prev_yaw,
                    curr_pos,
                    curr_yaw,
                    forward_yaw=curr_yaw if command_yaw is None else command_yaw,
                )
                prev_pos = curr_pos
                prev_yaw = curr_yaw
            action_block = batch_actions
            control_block = batch_controls
            for local_idx, wid in enumerate(batch_walk_ids):
                row_start = (walk_offset + local_idx) * steps
                row_end = row_start + steps
                poses_out[row_start:row_end] = sub_poses[local_idx]
                actions_out[row_start:row_end] = action_block[local_idx]
                v_fwd_out[row_start:row_end] = sub_v_fwd[local_idx]
                v_turn_out[row_start:row_end] = sub_v_turn[local_idx]
                step_out[row_start:row_end] = np.arange(steps, dtype=np.int32)
                walk_ids_out[row_start:row_end] = wid
                controls_out[row_start:row_end] = control_block[local_idx]
            walk_offset += k
    finally:
        env.close()
    elapsed = time.perf_counter() - t0_global
    print(
        f"[collect_single_gpu] {total_logical_commands} logical commands/data rows in {elapsed:.2f}s = {total_logical_commands / elapsed:,.0f} logical commands/data rows/s (env-create {env_create_s:.2f}s, frame copy {frame_copy_s:.2f}s, shared_frames={frames_out is not None})"
    )
    if isinstance(frames_buf, np.memmap):
        frames_buf.flush()
    frames_result = frames_buf.reshape(T, H, W, 3)
    return TrainingData(
        frames=frames_result,
        poses=poses_out,
        actions=actions_out,
        v_fwd=v_fwd_out,
        v_turn=v_turn_out,
        step=step_out,
        walk_ids=walk_ids_out,
        controls=controls_out,
    )


@dataclass
class _ShardJob:
    """Picklable job description for one GPU shard worker."""

    level: BenchmarkLevel
    dynamics: DynamicsConfig
    train: TrainDataConfig
    walk_plan: WalkPlan
    gpu_id: int
    walk_ids: list[int]
    worlds_per_batch: int
    bank_path: str | None
    env_id: str
    out_path: str  # where the child writes its shard .npz
    shared_frames_path: str
    frames_row_offset: int = 0  # row offset into shared memmap for this shard


def _shard_worker(job: _ShardJob) -> str:
    """Write frames into the shared array and return the smaller arrays by file."""
    data = collect_single_gpu(
        job.level,
        job.dynamics,
        job.train,
        job.walk_plan,
        gpu_id=job.gpu_id,
        worlds_per_batch=job.worlds_per_batch,
        walk_ids=job.walk_ids,
        bank_path=job.bank_path,
        env_id=job.env_id,
        shared_episode=True,
        frames_out=(job.shared_frames_path, job.frames_row_offset),
    )
    assert data.controls is not None
    np.savez(
        job.out_path,
        poses=data.poses,
        actions=data.actions,
        v_fwd=data.v_fwd,
        v_turn=data.v_turn,
        step=data.step,
        walk_ids=data.walk_ids,
        controls=data.controls,
        allow_pickle=True,
    )
    return job.out_path


def collect_training_data(
    level: BenchmarkLevel,
    dynamics: DynamicsConfig,
    train: TrainDataConfig,
    *,
    bank_path: str | None,
    env_id: str,
    gpu_ids: Sequence[int] | None = None,
    worlds_per_batch: int = 4096,
) -> TrainingData:
    """Generate one walk plan, collect contiguous shards, then add odometry noise."""

    resolved_gpu_ids: list[int]
    if gpu_ids is None:
        try:
            import torch  # lazy — keep module-level import-free

            n_cuda: int = torch.cuda.device_count()
        except Exception:
            n_cuda = 0
        resolved_gpu_ids = list(range(n_cuda)) if n_cuda > 0 else [0]
    else:
        resolved_gpu_ids = list(gpu_ids)

    if not resolved_gpu_ids:
        resolved_gpu_ids = [0]

    walk_plan = precompute_walks(level, train, dynamics=dynamics)
    n_walks = train.n_walks

    n_gpus = len(resolved_gpu_ids)
    shards: list[list[int]] = [list(arr) for arr in np.array_split(np.arange(n_walks), n_gpus) if len(arr) > 0]
    # Trim to actual number of non-empty shards (handles n_walks < n_gpus)
    active_gpus = resolved_gpu_ids[: len(shards)]

    if len(active_gpus) == 1:
        data = collect_single_gpu(
            level,
            dynamics,
            train,
            walk_plan,
            gpu_id=active_gpus[0],
            worlds_per_batch=worlds_per_batch,
            walk_ids=shards[0],
            bank_path=bank_path,
            env_id=env_id,
            shared_episode=True,
        )

        return _apply_odometry_noise(data, train)

    steps = int(train.steps_per_walk)
    H = int(dynamics.render_height)
    W = int(dynamics.render_width)

    # Compute per-shard T values and row offsets for the shared memmap.
    shard_T: list[int] = [len(s) * steps for s in shards]
    row_offsets: list[int] = []
    _running = 0
    for st in shard_T:
        row_offsets.append(_running)
        _running += st

    asm_dir = tempfile.mkdtemp(prefix="warpcraft_asm_")
    shared_frames_path = os.path.join(asm_dir, "frames_shared.dat")
    T_total = n_walks * steps
    # Pre-create the shared memmap (mode="w+" initialises to zeros).
    _shared_mm_init: npt.NDArray[np.uint8] = np.memmap(
        shared_frames_path, dtype=np.uint8, mode="w+", shape=(T_total, H, W, 3)
    )
    del _shared_mm_init  # flush + close; children open with mode="r+"

    with tempfile.TemporaryDirectory() as tmp_dir:
        jobs: list[_ShardJob] = []
        for i, (gid, walk_shard) in enumerate(zip(active_gpus, shards)):
            out_path = os.path.join(tmp_dir, f"shard_{i:04d}.npz")
            jobs.append(
                _ShardJob(
                    level=level,
                    dynamics=dynamics,
                    train=train,
                    walk_plan=walk_plan,
                    gpu_id=gid,
                    walk_ids=walk_shard,
                    worlds_per_batch=worlds_per_batch,
                    bank_path=bank_path,
                    env_id=env_id,
                    out_path=out_path,
                    shared_frames_path=shared_frames_path,
                    frames_row_offset=row_offsets[i],
                )
            )

        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(len(jobs)) as pool:
            shard_paths: list[str] = pool.map(_shard_worker, jobs)

        # Workers wrote frames directly to disjoint slices of the shared file.
        poses_parts: list[npt.NDArray[np.float32]] = []
        actions_parts: list[npt.NDArray[np.int32]] = []
        v_fwd_parts: list[npt.NDArray[np.float32]] = []
        v_turn_parts: list[npt.NDArray[np.float32]] = []
        step_parts: list[npt.NDArray[np.int32]] = []
        walk_ids_parts: list[npt.NDArray[np.int32]] = []
        controls_parts: list[npt.NDArray[np.float32]] = []
        for npz_path in shard_paths:
            with np.load(npz_path) as arc:
                poses_parts.append(arc["poses"])
                actions_parts.append(arc["actions"])
                v_fwd_parts.append(arc["v_fwd"])
                v_turn_parts.append(arc["v_turn"])
                step_parts.append(arc["step"])
                walk_ids_parts.append(arc["walk_ids"])
                if "controls" not in arc:
                    raise ValueError("WarpCraft shard is missing its nominal controls array.")
                controls_parts.append(arc["controls"])

    # Open the shared memmap for reading (children have already flushed).
    frames_mm: npt.NDArray[np.uint8] = np.memmap(shared_frames_path, dtype=np.uint8, mode="r", shape=(T_total, H, W, 3))

    frames_final = np.array(frames_mm)
    del frames_mm
    shutil.rmtree(asm_dir, ignore_errors=True)

    data = TrainingData(
        frames=frames_final,
        poses=np.concatenate(poses_parts),
        actions=np.concatenate(actions_parts),
        v_fwd=np.concatenate(v_fwd_parts),
        v_turn=np.concatenate(v_turn_parts),
        step=np.concatenate(step_parts),
        walk_ids=np.concatenate(walk_ids_parts),
        controls=np.concatenate(controls_parts),
    )

    return _apply_odometry_noise(data, train)
