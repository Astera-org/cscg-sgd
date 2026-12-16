"""Run the same discrete movement commands during collection and navigation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, cast

import numpy as np
import numpy.typing as npt

from .actions import FORWARD, TURN_LEFT, TURN_RIGHT, Control
from .config import DynamicsConfig
from .levels import CELL_SCALE, BenchmarkLevel, validate_room
from .levels import bank_path as packaged_bank_path

if TYPE_CHECKING:
    from warpcraft.engine.runtime_policy import LightingMode, MovementConfig

_MOVE_SPEED_PER_UNIT = 60.0

_DEFAULT_FORWARD_STRIDE = 0.2

_NATIVE_DISTANCE = 1.0


def validate_level(level: BenchmarkLevel) -> None:
    """Validate the native-substep safety contract for a benchmark level."""
    if not math.isclose(float(level.cell_scale), float(CELL_SCALE), rel_tol=0.0, abs_tol=1e-07):
        raise ValueError(
            f"memory-maze control requires the installed {CELL_SCALE:g}-unit wall scale, got cell_scale={level.cell_scale!r}"
        )


def _validate_multiplier_range(
    *,
    enabled: bool,
    low: float,
    high: float,
    field: str,
) -> None:
    if enabled and (not math.isfinite(low) or not math.isfinite(high) or low < 0.0 or high < low):
        raise ValueError(f"{field} bounds must be finite and satisfy 0 <= min <= max, got [{low}, {high}]")


def validate_controller_dynamics(config: DynamicsConfig) -> None:
    """Validate all WarpCraft actuator knobs used by the shared controller."""
    for enabled, retain, field in (
        (config.move_inertia_enabled, config.move_inertia_retain, "move_inertia_retain"),
        (config.camera_inertia_enabled, config.camera_inertia_retain, "camera_inertia_retain"),
    ):
        if enabled and (not math.isfinite(retain) or not 0.0 <= retain <= 1.0):
            raise ValueError(f"{field} must be finite and in [0, 1], got {retain!r}")
    _validate_multiplier_range(
        enabled=config.move_noise_enabled,
        low=float(config.move_noise_min),
        high=float(config.move_noise_max),
        field="move-noise",
    )
    _validate_multiplier_range(
        enabled=config.camera_noise_enabled,
        low=float(config.camera_noise_min),
        high=float(config.camera_noise_max),
        field="camera-noise",
    )
    if not math.isfinite(float(config.turn_angle_deg)):
        raise ValueError(f"turn_angle_deg must be finite, got {config.turn_angle_deg!r}")


def discrete_forward_stride(config: DynamicsConfig) -> float:
    """Return one discrete native stride, rejecting unsafe macro actions."""
    stride = _DEFAULT_FORWARD_STRIDE if config.forward_stride is None else float(config.forward_stride)
    if not math.isfinite(stride) or stride < 0.0:
        raise ValueError(f"discrete forward_stride must be finite and nonnegative, got {stride!r}")
    if stride > _NATIVE_DISTANCE:
        raise ValueError(
            "discrete forward_stride cannot exceed 1.0 because discrete commands execute one native movement step."
        )
    return stride


def discrete_control(action_id: int, config: DynamicsConfig) -> Control:
    """Map one categorical eval action to its nominal physical command."""
    if action_id == FORWARD:
        return Control(v_forward=discrete_forward_stride(config), v_turn=0.0)
    if action_id not in (TURN_LEFT, TURN_RIGHT):
        raise ValueError(f"unknown eval action id {action_id!r}")
    turn = math.radians(float(config.turn_angle_deg))
    if not math.isfinite(turn):
        raise ValueError(f"turn_angle_deg must be finite, got {config.turn_angle_deg!r}")
    return Control(v_forward=0.0, v_turn=-turn if action_id == TURN_LEFT else turn)


def movement_from_dynamics(config: DynamicsConfig) -> MovementConfig:
    """The engine handles movement noise. The controller applies turn noise."""
    import dataclasses

    from warpcraft.env.new_memory_maze import MEMORY_MAZE_MOVEMENT

    validate_controller_dynamics(config)
    return dataclasses.replace(
        MEMORY_MAZE_MOVEMENT,
        move_speed=_NATIVE_DISTANCE * _MOVE_SPEED_PER_UNIT,
        look_delta_deg=float(config.turn_angle_deg),
        move_inertia_enabled=bool(config.move_inertia_enabled),
        move_inertia_retain=float(config.move_inertia_retain),
        camera_inertia_enabled=False,
        camera_inertia_retain=0.0,
        move_noise_enabled=bool(config.move_noise_enabled),
        move_noise_min=float(config.move_noise_min),
        move_noise_max=float(config.move_noise_max),
        camera_noise_enabled=False,
        camera_noise_min=1.0,
        camera_noise_max=1.0,
        noise_seed=int(config.noise_seed),
    )


class MazeEnvLike(Protocol):
    """Single-world interface used during navigation."""

    def reset(self) -> None: ...
    def teleport(self, *, x: float, y: float, z: float, yaw: float) -> None: ...
    def agent_pose(self) -> tuple[float, float, float, float]: ...
    def render(self) -> npt.NDArray[np.uint8]: ...
    def step_control(self, action_id: int) -> StepTrace: ...

    @property
    def done(self) -> bool: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class StepTrace:
    """Native state boundaries visited by one logical command."""

    positions: npt.NDArray[np.float32]  # (native_substeps + 1, 3), including start
    yaws: npt.NDArray[np.float32]  # (native_substeps + 1,), row 0 is pre-turn
    command_yaws: npt.NDArray[np.float32]  # post-noise/inertia, pre-movement yaw per world


@dataclass(frozen=True)
class ControlStepResult:
    """Post-turn command headings and optional native-boundary trace."""

    command_yaws: npt.NDArray[np.float32] | None
    trace: StepTrace | None


class _TensorLike(Protocol):
    """Minimal torch.Tensor surface used in this module."""

    def detach(self) -> _TensorLike: ...
    def cpu(self) -> _TensorLike: ...
    def item(self) -> float: ...
    def numpy(self) -> npt.NDArray[np.generic]: ...

    def __getitem__(self, idx: int) -> _TensorLike: ...


class _PlayerState(Protocol):
    pos: _TensorLike  # [N, 3] float32 GPU
    yaw: _TensorLike  # [N]    float32 GPU
    yaw_vel: _TensorLike  # [N] float32 GPU
    noise_identity: _TensorLike  # [N] int32 GPU
    step_count: _TensorLike  # [N] int32 GPU


class _FrameState(Protocol):
    rgba: _TensorLike  # [N, H, W, 4] uint8 GPU


class _EpisodeState(Protocol):
    done: _TensorLike  # [N] int/bool GPU


class MemoryMazeHandle(Protocol):
    """Structural type for the object returned by ``create_new_memory_maze``."""

    player: _PlayerState
    frame: _FrameState
    episode: _EpisodeState

    def step(self, action: object = ..., *, world_idx: int = ...) -> None: ...
    def render(self, *, force: bool = ...) -> None: ...
    def close(self) -> None: ...


class _BatchedTensorLike(Protocol):
    """Richer tensor surface for batched read/write access used in collection."""

    def clone(self) -> _BatchedTensorLike: ...
    def cpu(self) -> _BatchedTensorLike: ...
    def numpy(self) -> npt.NDArray[np.generic]: ...
    def zero_(self) -> _BatchedTensorLike: ...
    def index_fill_(self, dim: int, index: object, value: object) -> _BatchedTensorLike: ...

    def __getitem__(self, idx: object) -> _BatchedTensorLike: ...
    def __setitem__(self, idx: object, value: object) -> None: ...


class _BatchedPlayerState(Protocol):
    pos: _BatchedTensorLike  # [N, 3] float32 GPU
    vel: _BatchedTensorLike  # [N, 3] world-frame velocity float32 GPU
    yaw: _BatchedTensorLike  # [N]    float32 GPU
    yaw_vel: _BatchedTensorLike  # [N] float32 GPU
    move_intent: _BatchedTensorLike  # [N, 2] body-frame (forward, strafe) float32 GPU
    noise_identity: _BatchedTensorLike  # [N] int32 GPU
    step_count: _BatchedTensorLike  # [N] int32 GPU


class _BatchedFrameState(Protocol):
    rgba: _BatchedTensorLike  # [N, H, W, 4] uint8 GPU


class _BatchedEpisodeState(Protocol):
    action: _BatchedTensorLike  # [N, channels] int32 GPU
    render_dirty: _BatchedTensorLike  # [N] int32 GPU


class _BatchedEnvState(Protocol):
    targets_obtained: _BatchedTensorLike  # [N] int32 GPU


class BatchedMemoryMazeHandle(Protocol):
    """Batched WarpCraft tensors used for walk collection."""

    player: _BatchedPlayerState
    frame: _BatchedFrameState
    episode: _BatchedEpisodeState
    env_state: _BatchedEnvState
    torch_device: object  # torch.device
    device: object  # Warp device

    def step(self) -> None: ...
    def render(self, *, force: bool = ...) -> None: ...
    def close(self) -> None: ...


def step_control_worlds(
    env: BatchedMemoryMazeHandle,
    controls: npt.NDArray[np.float32] | npt.NDArray[np.float64],
    level: BenchmarkLevel,
    config: DynamicsConfig,
    *,
    capture_trace: bool = False,
    capture_command_yaws: bool = True,
    device_controls: object | None = None,
) -> ControlStepResult:
    """Advance each world by one action and optionally record both boundary poses."""
    import torch

    from .control_kernels import clear_move_intent, realize_command

    validate_controller_dynamics(config)
    validate_level(level)
    precise_values = np.asarray(controls, dtype=np.float64)
    if precise_values.ndim != 2 or precise_values.shape[1] != 2 or precise_values.shape[0] < 1:
        raise ValueError(f"controls must have shape (worlds, 2), got {precise_values.shape}")
    if not bool(np.all(np.isfinite(precise_values))):
        raise ValueError("controls must be finite")
    if bool(np.any(precise_values[:, 0] < 0.0)):
        raise ValueError("forward distances must be nonnegative")
    values = precise_values.astype(np.float32)
    world_count = int(values.shape[0])
    nominal_max = float(np.max(values[:, 0]))
    if nominal_max > _NATIVE_DISTANCE:
        raise ValueError(f"categorical execution cannot move more than 1.0 in one native step, got {nominal_max:g}")
    noise_max = float(config.move_noise_max) if config.move_noise_enabled else 1.0
    clearance = float(level.cell_scale)
    if nominal_max * noise_max >= clearance:
        raise ValueError(
            f"discrete forward command is not safe as one noisy native step: distance={nominal_max:g}, noise_max={noise_max:g}, clearance={clearance:g}"
        )
    device = env.torch_device
    initial_positions = (
        np.asarray(env.player.pos[0:world_count].cpu().numpy(), dtype=np.float32).copy() if capture_trace else None
    )
    yaw = np.asarray(env.player.yaw[0:world_count].cpu().numpy(), dtype=np.float32).copy() if capture_trace else None
    capture_command_yaws = capture_command_yaws or capture_trace
    command_yaw_tensor = realize_command(env, precise_values, config, device_controls=device_controls)
    position_trace = [initial_positions] if initial_positions is not None else None
    yaw_trace = [yaw] if yaw is not None else None

    try:
        env.step()
        if position_trace is not None:
            if getattr(device, "type", None) == "cuda":
                torch.cuda.synchronize(device)
            position_trace.append(np.asarray(env.player.pos[0:world_count].cpu().numpy(), dtype=np.float32).copy())
            assert yaw_trace is not None
            yaw_trace.append(np.asarray(env.player.yaw[0:world_count].cpu().numpy(), dtype=np.float32).copy())
    finally:
        clear_move_intent(env, world_count)
    command_yaws: npt.NDArray[np.float32] | None = None
    if capture_command_yaws:
        import warp as wp

        wp.synchronize_device(str(env.device))
        command_yaws = np.asarray(command_yaw_tensor.detach().cpu().numpy(), dtype=np.float32)
    if position_trace is None:
        return ControlStepResult(command_yaws=command_yaws, trace=None)
    assert yaw_trace is not None
    assert command_yaws is not None
    trace = StepTrace(positions=np.stack(position_trace), yaws=np.stack(yaw_trace), command_yaws=command_yaws)
    return ControlStepResult(command_yaws=command_yaws, trace=trace)


class MazeEnv:
    """Expose one maze through NumPy poses and RGB images."""

    def __init__(self, env: MemoryMazeHandle, level: BenchmarkLevel, config: DynamicsConfig | None = None) -> None:
        self._env = env
        self.level = level
        self.dynamics = DynamicsConfig() if config is None else config

    @classmethod
    def from_level(
        cls,
        level: BenchmarkLevel,
        *,
        config: DynamicsConfig,
        bank_path: str | None,
        env_id: str,
        exec_mode: int = 1,
    ) -> MazeEnv:

        validate_level(level)
        validate_controller_dynamics(config)
        environment = create_benchmark_world(env_id, config, bank_path=bank_path, num_worlds=1, exec_mode=exec_mode)
        return cls(environment, level, config)

    def reset(self) -> None:
        """Prime one episode using the benchmark's established reset tick."""
        self._env.step()
        self._env.render(force=True)

    def teleport(self, *, x: float, y: float, z: float, yaw: float) -> None:
        """Move the player to an arbitrary pose and re-render."""
        from warpcraft.engine.player_position import set_player_position

        set_player_position(self._env, world_indices=[0], pos=(float(x), float(y), float(z)), yaw=float(yaw))
        self._env.render(force=True)

    def agent_pose(self) -> tuple[float, float, float, float]:
        """Return (x, y, z, yaw) of world 0's player as plain Python floats."""
        pos_np = self._env.player.pos[0].detach().cpu().numpy()
        yaw = float(self._env.player.yaw[0].detach().cpu().item())
        return (float(pos_np[0]), float(pos_np[1]), float(pos_np[2]), yaw)

    def render(self) -> npt.NDArray[np.uint8]:
        """Return the latest frame as an (H, W, 3) uint8 numpy array (RGB)."""
        rgba_np = self._env.frame.rgba[0].detach().cpu().numpy()
        return np.ascontiguousarray(rgba_np[..., :3], dtype=np.uint8)

    def step_control(self, action_id: int) -> StepTrace:
        """Execute one discrete action and return the motion used for odometry."""
        control = discrete_control(int(action_id), self.dynamics)
        result = step_control_worlds(
            cast(BatchedMemoryMazeHandle, self._env),
            np.asarray([[control.v_forward, control.v_turn]], dtype=np.float64),
            self.level,
            self.dynamics,
            capture_trace=True,
        )
        self._env.render(force=True)
        trace = result.trace
        assert trace is not None
        return StepTrace(
            positions=trace.positions[:, 0, :],
            yaws=trace.yaws[:, 0],
            command_yaws=trace.command_yaws,
        )

    @property
    def done(self) -> bool:
        return bool(int(self._env.episode.done[0].item()) != 0)

    def close(self) -> None:
        self._env.close()


def lighting_mode(config: DynamicsConfig) -> LightingMode:
    """WarpCraft ``LightingMode`` for ``config.unlit``: UNLIT (uniform, the default) or LIT (direction-shaded)."""
    from warpcraft.engine.runtime_policy import LightingMode

    return LightingMode.UNLIT if config.unlit else LightingMode.LIT


def create_benchmark_world(
    env_id: str,
    config: DynamicsConfig,
    *,
    bank_path: str | None,
    num_worlds: int,
    gpu_id: int = 0,
    exec_mode: int = 1,
    shared_episode: bool = False,
) -> Any:
    """Create a maze with fixed visible targets for collection or navigation."""
    if bank_path is None:
        bank_path = str(packaged_bank_path(env_id))
    else:
        validate_room(env_id)
    from warpcraft.env.new_memory_maze import create_new_memory_maze

    if config.hide_targets:
        raise ValueError("The study uses visible targets.")
    environment = create_new_memory_maze(
        lighting_mode=lighting_mode(config),
        bank_path=bank_path,
        num_worlds=num_worlds,
        gpu_id=gpu_id,
        render_width=int(config.render_width),
        render_height=int(config.render_height),
        exec_mode=exec_mode,
        movement=movement_from_dynamics(config),
        freeze_targets=True,
        draw_target_border=False,
        shuffle_targets=False,
        auto_reset=False,
        max_episode_steps=int(config.max_steps),
        shared_episode=shared_episode,
    )
    return environment
