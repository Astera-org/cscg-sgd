from __future__ import annotations

import math
from typing import Literal

import msgspec

KenTextureMode = Literal["detailed", "plain"]

StartStrategy = Literal["trajectory", "random_pose"]

GoalObsSource = Literal["trajectory", "canonical"]

PolicyName = Literal["uniform_random_walk", "wall_avoiding_walk", "levy_walk"]

ControlMode = Literal["discrete", "continuous"]


def _validate_control_mode(mode: str, field: str) -> None:
    if mode not in ("discrete", "continuous"):
        raise ValueError(f"{field} must be 'discrete' or 'continuous', got {mode!r}.")


def normalized_yaw_radians(degrees: float) -> float:
    """Convert any finite degree value to the equivalent yaw in ``[-pi, pi]``."""
    return math.radians(math.remainder(degrees, 360.0))


def validate_start_yaw_config(
    start_yaws_deg: tuple[float, ...] | None,
    start_yaw_range_deg: tuple[float, float] | None,
) -> None:
    """Validate the mutually exclusive discrete and continuous yaw specifications."""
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
    texture_mode: KenTextureMode = "plain"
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
    """Parameters for training-trajectory collection.

    Collection runs ``n_walks`` independent walks of ``steps_per_walk`` steps
    each (total ``n_walks * steps_per_walk`` recorded steps); the defaults total
    4_096_000 steps. Walks start from random walkable cells for coverage and never
    reset on goal contact, so goals stay visible landmarks without fragmenting the
    record. Tests override the sizes to keep runs small.

    ``start_yaws_deg`` optionally samples each walk's initial heading uniformly from a
    discrete set. ``start_yaw_range_deg`` instead samples it uniformly from a continuous
    degree interval. Values are normalized modulo 360, and the two controls are mutually
    exclusive. When both are omitted, collectors retain their backend-specific heading
    policy.

    ``v_fwd_noise_std`` / ``v_turn_noise_std`` add zero-mean Gaussian noise (metres,
    radians) to the *perceived* odometry the model trains on — the recorded ``v_fwd`` /
    ``v_turn`` — leaving the ground-truth poses untouched. The defaults are ``0.02`` metres
    and ``0.035`` radians (about 2 degrees); set both to ``0.0`` for a clean collection.
    ``noise_seed`` seeds that noise alone,
    independent of ``seed`` (which drives walk starts/policy); :class:`EvalDataConfig`
    carries its own noise knobs with a different default seed so train and eval draw
    independent streams from the same distribution.
    """

    n_walks: int = 2048
    steps_per_walk: int = 2000
    policy: PolicyName = "uniform_random_walk"
    seed: int = 0
    gpu_ids: tuple[int, ...] | None = None
    """EGL render-device pool that collection workers round-robin across. ``None`` (default)
    auto-detects and uses ALL physical GPUs on the host; an explicit list pins those device
    ids; ``()`` disables pinning (one render device — CPU/Mesa, or a deterministic single-GPU
    run). Independent of ``ComputeConfig.gpu_ids`` (which is ``CUDA_VISIBLE_DEVICES`` for JAX)."""
    max_workers: int | None = None
    """Collection worker-process count. ``None`` uses all CPUs; concurrency is independent of
    ``gpu_ids`` (workers round-robin across the GPU pool regardless of how many there are)."""
    v_fwd_noise_std: float = 0.02
    v_turn_noise_std: float = 0.035
    noise_seed: int = 1
    start_yaws_deg: tuple[float, ...] | None = None
    start_yaw_range_deg: tuple[float, float] | None = None
    control_mode: ControlMode = "discrete"
    """How WarpCraft collection samples physical controls.

    ``"discrete"`` uses the existing fixed forward/left/right action magnitudes.
    ``"continuous"`` samples their magnitudes from ``forward_distance_range`` and
    ``turn_magnitude_range_deg``. Both modes retain the same recorded dataset schema;
    non-WarpCraft backends ignore this actuator-selection field.
    """
    forward_distance_range: tuple[float, float] | None = None
    """``[min, max]`` forward-distance sampling range in world units.

    Required when ``control_mode="continuous"`` and invalid in discrete mode.
    """
    turn_magnitude_range_deg: tuple[float, float] | None = None
    """``[min, max]`` turn-magnitude sampling range in degrees.

    Required when ``control_mode="continuous"`` and invalid in discrete mode; the
    sampled left/right action supplies the sign.
    """

    def __post_init__(self) -> None:
        _validate_control_mode(self.control_mode, "train.control_mode")
        validate_start_yaw_config(self.start_yaws_deg, self.start_yaw_range_deg)
        ranges = (
            ("forward_distance_range", self.forward_distance_range),
            ("turn_magnitude_range_deg", self.turn_magnitude_range_deg),
        )
        if self.control_mode == "discrete":
            configured = [name for name, value in ranges if value is not None]
            if configured:
                raise ValueError(f"{', '.join(configured)} may only be set when train.control_mode='continuous'.")
        else:
            missing = [name for name, value in ranges if value is None]
            if missing:
                raise ValueError(f"train.control_mode='continuous' requires {', '.join(missing)}.")
            for name, value in ranges:
                assert value is not None
                low, high = value
                if not math.isfinite(low) or not math.isfinite(high) or not 0.0 <= low <= high:
                    raise ValueError(f"{name} must contain finite, nonnegative [min, max] endpoints, got {value}.")
        # A negative std is silently no-op'd by the ``> 0.0`` gate downstream, so the
        # user would think noise is on and get a clean dataset instead; reject it loudly.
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
        # max_workers=0 was silently coerced to `os.cpu_count()` via Python's `or`
        # short-circuit — a nasty surprise for anyone reading their scheduler with the
        # value they set. Negative values silently recovered to 1 through max(1, ...).
        # Reject both so a misconfigured worker count is loud.
        if self.max_workers is not None and self.max_workers < 1:
            raise ValueError(f"max_workers must be >= 1 or None (unset -> all CPUs), got {self.max_workers}.")
        # Negative EGL device ids would poison the child processes' MUJOCO_EGL_DEVICE_ID
        # and only surface at env-build time in the child, with a confusing error.
        if self.gpu_ids is not None and any(i < 0 for i in self.gpu_ids):
            raise ValueError(f"gpu_ids must contain non-negative integer device ids, got {self.gpu_ids}.")

    @property
    def total_steps(self) -> int:
        return self.n_walks * self.steps_per_walk


class EvalDataConfig(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Parameters for building eval prompts.

    ``goals`` selects which of an environment's goal indices to evaluate; it must be unique
    (duplicates would silently overweight a goal in the pooled metric) and an empty tuple
    is the explicit "skip this env" signal. ``n_starts`` (>= 1) trials are built per goal.
    ``start_strategy`` picks where start poses come from (``trajectory`` keeps ``start_obs``
    in the training data; ``random_pose`` samples uniform walkable poses). ``goal_obs_source``
    picks how the goal image and target pose are produced. (Goal indices are range-checked
    against the actual level in ``build_eval_data``, which knows each env's goal count.)

    ``start_yaws_deg`` optionally controls eval-start heading by sampling uniformly from a
    discrete set. ``start_yaw_range_deg`` instead uses a continuous uniform degree interval.
    For ``random_pose`` the resulting sample is the pose yaw; for ``trajectory`` the
    configured set or interval filters candidate training frames by wrapped angular
    distance. The two controls are mutually exclusive. ``start_yaw_tolerance_deg`` is the
    trajectory filter's inclusive tolerance and must lie in ``[0, 180]``.

    ``goal_obs_min_distance`` is the minimum horizontal camera-to-goal distance, in
    world units, for trajectory and canonical goal views. Its ``2.0`` default requires
    two world units of camera standoff from the goal landmark.

    ``v_fwd_noise_std`` / ``v_turn_noise_std`` add zero-mean Gaussian noise (metres, radians)
    to the *perceived* odometry handed to an online planner each step (the ``ObsPacket``);
    ground-truth poses, and therefore scoring, are unaffected. Offline mode has no per-step
    odometry channel, so this is inert there. The defaults match training: ``0.02`` metres
    and ``0.035`` radians (about 2 degrees); set both to ``0.0`` for clean odometry.
    ``noise_seed`` (whose default differs from :class:`TrainDataConfig`'s) seeds the
    per-trial eval-noise stream, so eval noise is drawn independently of training noise.
    """

    goals: tuple[int, ...] = (0, 1, 2, 3, 4)
    n_starts: int = 10
    start_strategy: StartStrategy = "trajectory"
    goal_obs_source: GoalObsSource = "trajectory"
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
        # A negative std is silently no-op'd by the ``> 0.0`` gate downstream, so the
        # user would think noise is on and get clean odometry instead; reject it loudly.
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
    # Engine-native motion knobs (all default to no-op, keeping byte-identical
    # behaviour relative to the baseline; see DynamicsConfig for semantics).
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
    """eval.ken DynamicsConfig with warpcraft memory_maze values.

    ``turn_angle_deg`` and ``forward_stride`` define the categorical adapter:
    one turn requests ``turn_angle_deg`` and one FORWARD requests ``forward_stride``
    world units. Continuous collection ranges live in ``TrainDataConfig`` and direct
    navigation controls provide each command themselves. The defaults preserve the old
    coarse actions: 90-degree turns and half-cell (1.0-unit) strides — 2 actions per
    cell, chosen over full-cell so docking near goals has finer position resolution.

    The ``move_*`` / ``camera_*`` knobs and ``noise_seed`` configure the shared
    WarpCraft actuator (movement remains engine-side; turn noise/inertia is applied
    once per logical command). The study uses lit rendering.
    """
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
