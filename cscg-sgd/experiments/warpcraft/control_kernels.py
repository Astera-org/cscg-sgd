"""Apply noisy turns and set the movement intent for one engine step."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import warp as wp

from warpcraft.engine.contracts import RenderDirtyState
from warpcraft.engine.movement_kernels import (
    NOISE_CHANNEL_CAMERA,
    control_noise_factor,
)

from .config import DynamicsConfig


@wp.kernel
def _realize_command_kernel(
    nominal_controls: wp.array2d(dtype=wp.float64),
    noise_identity: wp.array(dtype=wp.int32),
    step_count: wp.array(dtype=wp.int32),
    player_yaw: wp.array(dtype=wp.float32),
    player_yaw_vel: wp.array(dtype=wp.float32),
    move_intent: wp.array2d(dtype=wp.float32),
    episode_action: wp.array2d(dtype=wp.int32),
    render_dirty: wp.array(dtype=wp.int32),
    command_yaw_out: wp.array(dtype=wp.float32),
    camera_noise_enabled: int,
    camera_noise_min: float,
    camera_noise_max: float,
    camera_inertia_enabled: int,
    camera_inertia_retain: float,
    noise_seed: int,
):
    world = wp.tid()
    logical_step = step_count[world] + 1

    turn_factor = float(1.0)
    if camera_noise_enabled != 0:
        turn_factor = control_noise_factor(
            noise_identity[world],
            logical_step,
            NOISE_CHANNEL_CAMERA,
            noise_seed,
            camera_noise_min,
            camera_noise_max,
        )
    noisy_turn = nominal_controls[world, 1] * wp.float64(turn_factor)

    realized_turn = noisy_turn
    if camera_inertia_enabled != 0:
        retain = wp.float64(camera_inertia_retain)
        realized_turn = wp.float64(player_yaw_vel[world]) * retain + noisy_turn * (wp.float64(1.0) - retain)
        player_yaw_vel[world] = wp.float32(realized_turn)

    yaw = wp.float64(player_yaw[world]) + realized_turn
    wrapped_yaw = wp.atan2(wp.sin(yaw), wp.cos(yaw))
    player_yaw[world] = wp.float32(wrapped_yaw)
    command_yaw_out[world] = wp.float32(wrapped_yaw)
    move_intent[world, 0] = wp.float32(nominal_controls[world, 0])
    move_intent[world, 1] = 0.0
    episode_action[world, 0] = 0
    episode_action[world, 1] = 0
    episode_action[world, 2] = 0
    render_dirty[world] = int(RenderDirtyState.VISUALS_INVALIDATED)


@wp.kernel
def _clear_move_intent_kernel(
    move_intent: wp.array2d(dtype=wp.float32),
):
    world = wp.tid()
    move_intent[world, 0] = 0.0
    move_intent[world, 1] = 0.0


def realize_command(
    env: Any,
    controls: npt.NDArray[np.float32] | npt.NDArray[np.float64],
    config: DynamicsConfig,
    *,
    device_controls: Any | None = None,
) -> Any:
    """Return the heading used to measure forward displacement."""
    import torch

    values = np.asarray(controls)
    world_count = int(values.shape[0])
    device = env.torch_device
    if device_controls is None:
        nominal_controls = torch.from_numpy(np.ascontiguousarray(values, dtype=np.float64)).to(device)
    else:
        nominal_controls = device_controls
        if nominal_controls.device != device or nominal_controls.dtype != torch.float64:
            raise ValueError("device_controls must already be float64 on env.torch_device")
        if not nominal_controls.is_contiguous():
            nominal_controls = nominal_controls.contiguous()
        if tuple(nominal_controls.shape) != (world_count, 2):
            raise ValueError(f"device_controls must have shape ({world_count}, 2), got {tuple(nominal_controls.shape)}")

    command_yaw = getattr(env, "_warpcraft_command_workspace", None)
    if command_yaw is None or int(command_yaw.numel()) < world_count:
        command_yaw = torch.empty(world_count, dtype=torch.float32, device=device)
        setattr(env, "_warpcraft_command_workspace", command_yaw)
    command_yaw = command_yaw[:world_count]
    wp.launch(
        _realize_command_kernel,
        dim=world_count,
        inputs=[
            wp.from_torch(nominal_controls, dtype=wp.float64),
            wp.from_torch(env.player.noise_identity, dtype=wp.int32),
            wp.from_torch(env.player.step_count, dtype=wp.int32),
            wp.from_torch(env.player.yaw, dtype=wp.float32),
            wp.from_torch(env.player.yaw_vel, dtype=wp.float32),
            wp.from_torch(env.player.move_intent, dtype=wp.float32),
            wp.from_torch(env.episode.action, dtype=wp.int32),
            wp.from_torch(env.episode.render_dirty, dtype=wp.int32),
            wp.from_torch(command_yaw, dtype=wp.float32),
            int(config.camera_noise_enabled),
            float(config.camera_noise_min),
            float(config.camera_noise_max),
            int(config.camera_inertia_enabled),
            float(config.camera_inertia_retain),
            int(config.noise_seed),
        ],
        device=env.device,
    )
    return command_yaw


def clear_move_intent(env: Any, world_count: int) -> None:
    """Clear controller intent after queued native movement on Warp's stream."""
    wp.launch(
        _clear_move_intent_kernel,
        dim=world_count,
        inputs=[wp.from_torch(env.player.move_intent, dtype=wp.float32)],
        device=env.device,
    )
