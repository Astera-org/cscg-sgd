"""Decode the settings and saved configurations for the two navigation studies."""

from __future__ import annotations

import math
from typing import Literal

import msgspec

TextureMode = Literal["detailed", "plain"]

PolicyName = Literal["uniform_random_walk"]


def normalized_yaw_radians(degrees: float) -> float:
    """Convert any finite degree value to the equivalent yaw in ``[-pi, pi]``."""
    return math.radians(math.remainder(degrees, 360.0))


def validate_start_yaw_config(
    start_yaws_deg: tuple[float, ...] | None,
    start_yaw_range_deg: tuple[float, float] | None,
) -> None:
    """Check the allowed headings or heading range."""
    if start_yaws_deg is not None and start_yaw_range_deg is not None:
        raise ValueError("start_yaws_deg and start_yaw_range_deg are mutually exclusive; set at most one.")

    if start_yaws_deg is not None:
        if not start_yaws_deg:
            raise ValueError("start_yaws_deg must be non-empty or None.")
        if not all(math.isfinite(value) for value in start_yaws_deg):
            raise ValueError(f"start_yaws_deg must contain only finite values, got {start_yaws_deg}.")
        canonical = tuple(value % 360.0 for value in start_yaws_deg)
        has_modulo_duplicate = any(
            abs(math.remainder(first - second, 360.0)) <= 1e-12
            for index, first in enumerate(canonical)
            for second in canonical[index + 1 :]
        )
        if has_modulo_duplicate:
            raise ValueError(
                "start_yaws_deg must be unique modulo 360 degrees "
                f"(equivalent choices would be sampled more often), got {start_yaws_deg}."
            )

    if start_yaw_range_deg is not None:
        low, high = start_yaw_range_deg
        span = high - low
        if not math.isfinite(low) or not math.isfinite(high):
            raise ValueError(f"start_yaw_range_deg endpoints must be finite, got {start_yaw_range_deg}.")
        if not 0.0 < span <= 360.0:
            raise ValueError(
                f"start_yaw_range_deg must be ordered [low, high] with span in (0, 360], got {start_yaw_range_deg}."
            )


class DynamicsConfig(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Study dynamics, including the fields stored in the original run records."""

    turn_angle_deg: float = 90.0
    yaw_momentum: bool = False
    wait_for_settle: bool = True
    render_width: int = 64
    render_height: int = 64
    texture_mode: TextureMode = "plain"
    target_radius: float = 0.45
    target_border_width: int = 0
    max_steps: int = 10000
    forward_stride: float | None = None
    move_inertia_enabled: bool = False
    move_inertia_retain: float = 0.0
    camera_inertia_enabled: bool = False
    camera_inertia_retain: float = 0.0
    move_noise_enabled: bool = False
    move_noise_min: float = 1.0
    move_noise_max: float = 1.0
    camera_noise_enabled: bool = False
    camera_noise_min: float = 1.0
    camera_noise_max: float = 1.0
    noise_seed: int = 0
    hide_targets: bool = False
    unlit: bool = True
    bump_sense: bool = False
    whisker_range: float | None = None
    agent_radius: float | None = None
    box_target_radius: float | None = None
    physics_timestep: float | None = None
    control_timestep: float | None = None
    max_settle_ticks: int | None = None
    render_samples: int | None = None
    precision_near_distance: float | None = None
    precision_far_distance: float | None = None
    precision_target_radius: float | None = None
    body_mass: float | None = None
    roll_damping: float | None = None
    roll_frictionloss: float | None = None
    contact_dim: int | None = None
    contact_friction: tuple[float, float, float] | None = None
    spin_gain: float | None = None
    spin_kp: float | None = None
    spin_ki: float | None = None
    spin_integral_max_torque: float | None = None
    max_torque: float | None = None
    pitch_gain: float | None = None
    head_mass: float | None = None
    yaw_rate_gain: float | None = None
    yaw_kp: float | None = None
    crouch_jump_distance: float | None = None
    crouch_jump_kp: float | None = None
    crouch_jump_kv: float | None = None
    crouch_jump_max_force: float | None = None


class TrainDataConfig(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Walk lengths, start headings and odometry noise for collection."""

    n_walks: int = 2048
    steps_per_walk: int = 2000
    policy: PolicyName = "uniform_random_walk"
    seed: int = 0
    gpu_ids: tuple[int, ...] | None = None
    max_workers: int | None = None
    v_fwd_noise_std: float = 0.02
    v_turn_noise_std: float = 0.035
    noise_seed: int = 1
    start_yaws_deg: tuple[float, ...] | None = None
    start_yaw_range_deg: tuple[float, float] | None = None
    control_mode: Literal["discrete"] = "discrete"
    # Recorded configurations include both range fields, unset for fixed actions.
    forward_distance_range: tuple[float, float] | None = None
    turn_magnitude_range_deg: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if (
            self.control_mode != "discrete"
            or self.forward_distance_range is not None
            or self.turn_magnitude_range_deg is not None
        ):
            raise ValueError("The study uses fixed discrete actions.")
        validate_start_yaw_config(self.start_yaws_deg, self.start_yaw_range_deg)
        if self.v_fwd_noise_std < 0.0:
            raise ValueError(
                f"v_fwd_noise_std must be >= 0, got {self.v_fwd_noise_std} "
                "(negative would silently disable noise instead of producing it)."
            )
        if self.v_turn_noise_std < 0.0:
            raise ValueError(
                f"v_turn_noise_std must be >= 0, got {self.v_turn_noise_std} "
                "(negative would silently disable noise instead of producing it)."
            )
        if self.max_workers is not None and self.max_workers < 1:
            raise ValueError(f"max_workers must be positive or None, got {self.max_workers}.")
        if self.gpu_ids is not None and any(i < 0 for i in self.gpu_ids):
            raise ValueError(f"gpu_ids must contain non-negative integer device ids, got {self.gpu_ids}.")

    @property
    def total_steps(self) -> int:
        return self.n_walks * self.steps_per_walk


class EvalDataConfig(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Choose goal views and starts from recorded walks and set evaluation noise."""

    goals: tuple[int, ...] = (0, 1, 2, 3, 4)
    n_starts: int = 10
    start_strategy: Literal["trajectory"] = "trajectory"
    goal_obs_source: Literal["trajectory"] = "trajectory"
    gif_examples_per_goal: int = 0
    seed: int = 0
    v_fwd_noise_std: float = 0.02
    v_turn_noise_std: float = 0.035
    noise_seed: int = 2
    start_yaws_deg: tuple[float, ...] | None = None
    start_yaw_range_deg: tuple[float, float] | None = None
    start_yaw_tolerance_deg: float = 0.5
    goal_obs_min_distance: float = 2.0

    def __post_init__(self) -> None:
        if len(set(self.goals)) != len(self.goals):
            raise ValueError(f"eval goals must be unique (duplicates overweight a goal), got {self.goals}.")
        if self.n_starts < 1:
            raise ValueError(f"n_starts must be >= 1, got {self.n_starts} (use goals=() to skip an env).")
        validate_start_yaw_config(self.start_yaws_deg, self.start_yaw_range_deg)
        if not math.isfinite(self.start_yaw_tolerance_deg) or not 0.0 <= self.start_yaw_tolerance_deg <= 180.0:
            raise ValueError(
                f"start_yaw_tolerance_deg must be finite and in [0, 180], got {self.start_yaw_tolerance_deg}."
            )
        if not math.isfinite(self.goal_obs_min_distance) or self.goal_obs_min_distance < 0.0:
            raise ValueError(f"goal_obs_min_distance must be finite and >= 0, got {self.goal_obs_min_distance}.")
        if self.v_fwd_noise_std < 0.0:
            raise ValueError(
                f"v_fwd_noise_std must be >= 0, got {self.v_fwd_noise_std} "
                "(negative would silently disable noise instead of producing it)."
            )
        if self.v_turn_noise_std < 0.0:
            raise ValueError(
                f"v_turn_noise_std must be >= 0, got {self.v_turn_noise_std} "
                "(negative would silently disable noise instead of producing it)."
            )


MAZE_FORWARD_STRIDE = 1.0


def maze_dynamics(
    *,
    render_width: int = 64,
    render_height: int = 64,
    target_radius: float = 0.8,
    turn_angle_deg: float = 90.0,
    forward_stride: float = MAZE_FORWARD_STRIDE,
    move_inertia_enabled: bool = False,
    move_inertia_retain: float = 0.0,
    camera_inertia_enabled: bool = False,
    camera_inertia_retain: float = 0.0,
    move_noise_enabled: bool = False,
    move_noise_min: float = 1.0,
    move_noise_max: float = 1.0,
    camera_noise_enabled: bool = False,
    camera_noise_min: float = 1.0,
    camera_noise_max: float = 1.0,
    noise_seed: int = 0,
    hide_targets: bool = False,
    unlit: bool = True,
    bump_sense: bool = False,
    whisker_range: float | None = None,
    max_steps: int = 1000,
) -> DynamicsConfig:
    """Configure rendering, movement and noise for the maze engine."""
    return DynamicsConfig(
        render_width=render_width,
        render_height=render_height,
        target_radius=target_radius,
        turn_angle_deg=turn_angle_deg,
        forward_stride=forward_stride,
        move_inertia_enabled=move_inertia_enabled,
        move_inertia_retain=move_inertia_retain,
        camera_inertia_enabled=camera_inertia_enabled,
        camera_inertia_retain=camera_inertia_retain,
        move_noise_enabled=move_noise_enabled,
        move_noise_min=move_noise_min,
        move_noise_max=move_noise_max,
        camera_noise_enabled=camera_noise_enabled,
        camera_noise_min=camera_noise_min,
        camera_noise_max=camera_noise_max,
        noise_seed=noise_seed,
        hide_targets=hide_targets,
        unlit=unlit,
        bump_sense=bump_sense,
        whisker_range=whisker_range,
        max_steps=max_steps,
    )
