from __future__ import annotations

import hashlib
import math
import operator
from dataclasses import dataclass
from typing import Callable, Protocol, TypeVar, cast, runtime_checkable

import numpy as np
import numpy.typing as npt

from .actions import NO_DISCRETE_ACTION, ContinuousControl
from .config import ControlMode, DynamicsConfig, EvalDataConfig
from .env_adapter import ContinuousStepTrace, MazeEnvLike, discrete_control
from .eval_data import EvalPrompt, EvalTrial
from .levels import BenchmarkLevel, position_delta, position_distance


def wrap_angle(angle: float) -> float:
    """Wrap ``angle`` to ``(-pi, pi]``."""
    return math.atan2(math.sin(angle), math.cos(angle))


STOP = -1


@dataclass(frozen=True)
class ObsPacket:
    """What the benchmark hands an online planner each step.

    ``v_fwd`` / ``v_turn`` are the realized odometry (forward metres, yaw radians)
    produced by the *previous* action, both zero on the first step.

    The study leaves the optional collision observations unset.
    """

    rgb: npt.NDArray[np.uint8]  # (H, W, 3) first-person view at the current step
    v_fwd: float
    v_turn: float
    t: int
    bumped: bool | None = None
    whiskers: npt.NDArray[np.float32] | None = None  # (3,) ahead, left, right; world units


@runtime_checkable
class OnlinePlanner(Protocol):
    """Closed-loop planner: re-plan every step until it returns :data:`STOP`."""

    def reset(self, prompt: EvalPrompt) -> None: ...

    def act(self, packet: ObsPacket) -> int: ...


@dataclass(frozen=True)
class TrialRollout:
    """The recorded outcome of executing one answer in the environment."""

    mode: str  # "offline" or "online"
    actions: np.ndarray  # (n,) int32, the actions actually executed
    pose_path: np.ndarray  # (n+1, 4) float32 [x, y, z, yaw], including the start pose
    final_pose: np.ndarray  # (4,) float32
    path_length_m: float  # total distance travelled along the path
    min_distance_m: float  # closest the agent ever came to the goal viewpoint
    stopped: bool  # did the plan/model end the trial itself (vs hitting the budget)?
    frames: np.ndarray | None  # (n+1, H, W, 3) uint8 if recorded, else None


_LevelT = TypeVar("_LevelT", bound=BenchmarkLevel)

EnvFactory = Callable[[_LevelT, DynamicsConfig], MazeEnvLike]


@dataclass(frozen=True)
class WarpCraftTrialRollout(TrialRollout):
    """WarpCraft rollout with a native-boundary path reserved for schematics."""

    topdown_pose_path: npt.NDArray[np.float32]
    # (n+1, H, W, 3) uint8 follow-camera frames for visual inspection only, else None.


class ContinuousOnlinePlanner(Protocol):
    """Online planner variant that may issue physical continuous controls."""

    def reset(self, prompt: EvalPrompt) -> None: ...

    def act(self, packet: ObsPacket) -> int | ContinuousControl: ...


class _Indexable(Protocol):
    def __index__(self) -> int: ...


def _navigation_control(
    action: object,
    mode: ControlMode,
    dynamics: DynamicsConfig,
) -> tuple[ContinuousControl, int]:
    """Adapt one planner output to the shared physical controller.

    The returned integer is the value retained in :class:`TrialRollout.actions`.
    Discrete planners keep their categorical id; an arbitrary continuous command
    has no honest categorical equivalent and therefore retains the existing
    ``NO_DISCRETE_ACTION`` sentinel.
    """
    if mode == "continuous":
        if not isinstance(action, ContinuousControl):
            raise ValueError(
                "run.navigation_control_mode='continuous' requires the planner to return ContinuousControl or STOP."
            )
        return action, NO_DISCRETE_ACTION
    if mode != "discrete":
        raise ValueError(f"navigation_control_mode must be 'discrete' or 'continuous', got {mode!r}.")
    if isinstance(action, ContinuousControl):
        raise ValueError(
            "run.navigation_control_mode='discrete' requires a categorical "
            "FORWARD/TURN_LEFT/TURN_RIGHT action or STOP, not ContinuousControl."
        )
    try:
        action_id = operator.index(cast(_Indexable, action))
    except TypeError as exc:
        raise ValueError(
            "run.navigation_control_mode='discrete' requires an integer FORWARD/TURN_LEFT/TURN_RIGHT action or STOP."
        ) from exc

    return discrete_control(action_id, dynamics), action_id


def _odometry(
    before: tuple[float, float, float, float],
    after: tuple[float, float, float, float],
    *,
    level: BenchmarkLevel | None = None,
    forward_yaw: float | None = None,
) -> tuple[float, float]:
    """Realized ``(v_fwd, v_turn)`` between two ``(x, y, z, yaw)`` poses.

    WarpCraft projects forward displacement onto (sin(yaw), cos(yaw)).
    """
    dx = after[0] - before[0]
    dy = after[1] - before[1]
    yaw = before[3] if forward_yaw is None else forward_yaw
    v_fwd = dx * math.sin(yaw) + dy * math.cos(yaw)
    v_turn = wrap_angle(after[3] - before[3])
    return (v_fwd, v_turn)


def _continuous_trace_metrics(
    level: BenchmarkLevel, trace: ContinuousStepTrace
) -> tuple[float, float, float, npt.NDArray[np.float64]]:
    """Aggregate odometry and path length over one logical continuous command."""
    positions = np.asarray(trace.positions, dtype=np.float64)
    yaws = np.asarray(trace.yaws, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3 or len(positions) < 2:
        raise RuntimeError(
            f"continuous step trace positions must have shape (native_substeps + 1, 3), got {positions.shape}"
        )
    if yaws.shape != (len(positions),):
        raise RuntimeError(
            f"continuous step trace yaws must have one entry per position, got {yaws.shape} for {len(positions)} positions"
        )
    if not bool(np.all(np.isfinite(positions))) or not bool(np.all(np.isfinite(yaws))):
        raise RuntimeError("continuous step trace positions and yaws must be finite")
    command_yaws = np.asarray(trace.command_yaws, dtype=np.float64)
    if command_yaws.shape != (1,) or not bool(np.all(np.isfinite(command_yaws))):
        raise RuntimeError(
            f"single-world continuous step trace command_yaws must have shape (1,) and be finite, got {command_yaws.shape}"
        )
    forward_parts: list[float] = []
    turn_parts: list[float] = []
    path_parts: list[float] = []
    for index in range(len(positions) - 1):
        before_pose = (
            float(positions[index, 0]),
            float(positions[index, 1]),
            float(positions[index, 2]),
            float(yaws[index]),
        )
        after_pose = (
            float(positions[index + 1, 0]),
            float(positions[index + 1, 1]),
            float(positions[index + 1, 2]),
            float(yaws[index + 1]),
        )
        movement_yaw = float(command_yaws[0]) if index == 0 else float(yaws[index])
        segment_forward, segment_turn = _odometry(
            before_pose,
            after_pose,
            level=level,
            forward_yaw=movement_yaw,
        )
        forward_parts.append(segment_forward)
        turn_parts.append(segment_turn)
        segment_delta = position_delta(level, before_pose[:3], after_pose[:3])
        path_parts.append(float(np.linalg.norm(segment_delta)))
    return (math.fsum(forward_parts), math.fsum(turn_parts), math.fsum(path_parts), positions)


def _finish(
    actions: list[int],
    pose_path: list[tuple[float, float, float, float]],
    min_distance: float,
    *,
    stopped: bool,
    frames: list[npt.NDArray[np.uint8]] | None,
    level: BenchmarkLevel | None = None,
    path_length_m: float | None = None,
    topdown_pose_path: list[tuple[float, float, float, float]] | None = None,
) -> WarpCraftTrialRollout:
    poses = np.asarray(pose_path, dtype=np.float32)
    if path_length_m is None:
        if len(poses) > 1:
            delta = np.diff(poses[:, :3], axis=0)
            path_length_m = float(np.linalg.norm(delta, axis=1).sum())
        else:
            path_length_m = 0.0
    return WarpCraftTrialRollout(
        mode="online",
        actions=np.asarray(actions, dtype=np.int32),
        pose_path=poses,
        final_pose=poses[-1],
        path_length_m=float(path_length_m),
        min_distance_m=float(min_distance),
        stopped=stopped,
        frames=np.asarray(frames, dtype=np.uint8) if frames is not None else None,
        topdown_pose_path=np.asarray(pose_path if topdown_pose_path is None else topdown_pose_path, dtype=np.float32),
    )


def simulate_online(
    env_factory: EnvFactory[_LevelT],
    level: _LevelT,
    trial: EvalTrial,
    planner: OnlinePlanner | ContinuousOnlinePlanner,
    dynamics: DynamicsConfig,
    *,
    max_actions: int,
    navigation_control_mode: ControlMode = "discrete",
    record_frames: bool = False,
    v_fwd_noise_std: float = 0.0,
    v_turn_noise_std: float = 0.0,
    noise_rngs: tuple[np.random.Generator, np.random.Generator] | None = None,
) -> WarpCraftTrialRollout:
    """Drive ``planner`` step by step from the trial's start pose until STOP or budget.

    ``env_factory`` is called once to create the environment; the factory receives the
    ``MazeLevel`` and ``DynamicsConfig`` so it can configure render resolution, physics,
    etc. The returned env is closed in a ``finally`` block regardless of outcome.

    When ``noise_rngs`` is given (a ``(fwd_rng, turn_rng)`` pair), zero-mean Gaussian
    noise (``v_fwd_noise_std`` metres, ``v_turn_noise_std`` radians) is added to the
    realized odometry *handed to the planner* each step. The recorded ``pose_path`` (and thus
    scoring) stays the clean ground truth; continuous path length and closest approach
    use every native physics substep while ``pose_path`` keeps one row per logical
    command. The first step's odometry is ``0`` (no prior action) and is left clean.

    ``navigation_control_mode`` affects only the planner-facing representation.
    Categorical actions are converted to physical controls before execution; direct
    continuous controls skip that conversion. STOP is handled before either path and
    consumes neither an action-budget unit nor a physical step.

    """
    if navigation_control_mode not in ("discrete", "continuous"):
        raise ValueError(
            f"navigation_control_mode must be 'discrete' or 'continuous', got {navigation_control_mode!r}."
        )
    if dynamics.bump_sense or dynamics.whisker_range is not None:
        raise ValueError("The study uses visual observations and odometry only.")
    env = env_factory(level, dynamics)
    # Movement noise/inertia stay engine-native; turn noise/inertia are applied by
    # the shared controller. The harness replaces dynamics.noise_seed per trial
    # before construction, so both paths receive the trial-specific seed.
    goal_xyz = trial.goal_pose[:3].astype(np.float64)
    try:
        env.reset()
        env.teleport(
            x=float(trial.start_pose[0]),
            y=float(trial.start_pose[1]),
            z=float(trial.start_pose[2]),
            yaw=float(trial.start_pose[3]),
        )
        planner.reset(trial.prompt)
        pose_path: list[tuple[float, float, float, float]] = [env.agent_pose()]
        topdown_pose_path = list(pose_path)
        frames: list[npt.NDArray[np.uint8]] | None = [env.render()] if record_frames else None

        min_distance = position_distance(level, pose_path[0][:3], goal_xyz)
        executed: list[int] = []
        v_fwd, v_turn = 0.0, 0.0
        stopped = False
        continuous_path_length = 0.0
        for t in range(max_actions):
            action = planner.act(ObsPacket(rgb=env.render(), v_fwd=v_fwd, v_turn=v_turn, t=t))
            if action == STOP:
                stopped = True
                break
            control, recorded_action = _navigation_control(action, navigation_control_mode, dynamics)
            trace = env.step_continuous(
                control,
                subdivide=navigation_control_mode == "continuous",
            )
            executed.append(recorded_action)
            after = env.agent_pose()
            v_fwd, v_turn, path_increment, trace_positions = _continuous_trace_metrics(
                level,
                trace,
            )
            continuous_path_length += path_increment
            trace_yaws = np.asarray(trace.yaws, dtype=np.float64)
            topdown_pose_path.extend(
                (
                    float(position[0]),
                    float(position[1]),
                    float(position[2]),
                    float(yaw),
                )
                for position, yaw in zip(trace_positions[1:], trace_yaws[1:], strict=True)
            )
            if noise_rngs is not None:
                # Noise only the perceived odometry; `after` is recorded clean for scoring.
                # Two independent streams: toggling v_fwd_noise_std cannot shift v_turn draws.
                fwd_rng, turn_rng = noise_rngs
                if v_fwd_noise_std > 0.0:
                    v_fwd += float(fwd_rng.normal(0.0, v_fwd_noise_std))
                if v_turn_noise_std > 0.0:
                    v_turn += float(turn_rng.normal(0.0, v_turn_noise_std))
            pose_path.append(after)
            min_distance = min(
                min_distance,
                *(position_distance(level, position, goal_xyz) for position in trace_positions[1:]),
            )
            if frames is not None:
                frames.append(env.render())
            if env.done:
                break
    finally:
        env.close()
    return _finish(
        executed,
        pose_path,
        min_distance,
        stopped=stopped,
        frames=frames,
        level=level,
        path_length_m=continuous_path_length,
        topdown_pose_path=topdown_pose_path,
    )


@dataclass(frozen=True)
class TrialResult:
    env_id: str
    goal_id: int
    trial_id: int
    mode: str
    position_error_m: float
    success: bool  # ended within target_radius of the goal viewpoint (planning headline)
    reached: bool  # ever came within target_radius (closest approach; coverage)
    n_actions: int
    path_length_m: float
    goal_view_distance_m: float | None = None
    goal_view_facing_cosine: float | None = None


def score_trial(trial: EvalTrial, rollout: TrialRollout, dynamics: DynamicsConfig) -> TrialResult:
    position_error = float(np.linalg.norm(rollout.final_pose[:3] - trial.goal_pose[:3]))
    return TrialResult(
        env_id=trial.env_id,
        goal_id=trial.goal_id,
        trial_id=trial.trial_id,
        mode=rollout.mode,
        position_error_m=position_error,
        success=position_error <= dynamics.target_radius,
        reached=rollout.min_distance_m <= dynamics.target_radius,
        n_actions=int(len(rollout.actions)),
        path_length_m=rollout.path_length_m,
        goal_view_distance_m=trial.goal_view_distance_m,
        goal_view_facing_cosine=trial.goal_view_facing_cosine,
    )


def _trial_engine_noise_seed(dynamics: DynamicsConfig, trial: EvalTrial) -> int:
    """Per-trial engine noise seed derived from ``dynamics.noise_seed + env_slot``.

    Mirrors the odometry-noise seeding scheme: ``env_slot`` (not ``trial_id``) so each
    trial's engine stream is reproducible and stable across env reorderings.  Adding
    ``env_slot`` (0-indexed within this env's trials) gives each trial a distinct but
    deterministic hash lane.  When ``dynamics.noise_seed == 0`` all trials stay at
    seed 0, 1, 2, … — still diverse, and the default (base 0) is unchanged.
    """
    return dynamics.noise_seed + trial.env_slot


def _trial_noise_rngs(
    eval_config: EvalDataConfig, trial: EvalTrial
) -> tuple[np.random.Generator, np.random.Generator] | None:
    """Per-trial odometry-noise streams, seeded from ``(noise_seed, env_id, env_slot)``.

    Seeding from ``env_slot`` (not ``trial_id``)
    keeps each trial's noise reproducible and stable across env reorderings. Two
    independent child streams (fwd, turn) so toggling ``v_fwd_noise_std`` does not
    shift the v_turn draws. ``None`` when no eval noise is configured.
    """
    if eval_config.v_fwd_noise_std <= 0.0 and eval_config.v_turn_noise_std <= 0.0:
        return None
    env_key = int.from_bytes(hashlib.blake2b(trial.env_id.encode(), digest_size=8).digest(), "big")
    fwd_seq, turn_seq = np.random.SeedSequence([eval_config.noise_seed, env_key, trial.env_slot]).spawn(2)
    return (np.random.default_rng(fwd_seq), np.random.default_rng(turn_seq))
