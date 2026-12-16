from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Callable, TypeVar

import numpy as np
import numpy.typing as npt

from .collect import TrainingData
from .config import DynamicsConfig, EvalDataConfig, normalized_yaw_radians
from .env_adapter import MazeEnvLike
from .levels import (
    BenchmarkLevel,
    cell_center,
    goal_specs,
    navigable_cells,
    position_delta,
)


@dataclass(frozen=True)
class EvalPrompt:
    """The image-only prompt handed to a model — deliberately carries no ground truth.

    The benchmark is solved from images alone (the goal is a single RGB image), so a
    model receives only the two observations and an opaque ``trial_id`` (a running
    per-run index, unique across the whole run — including across environments — so a
    model that keys per-trial state on it cannot have two envs collide on the same id).
    It deliberately omits the poses, the goal color, and the resolvable ``env_id`` /
    ``goal_id``: those live on :class:`EvalTrial` and never reach a model through this
    prompt, so a model cannot recover the goal's world position via
    ``load_benchmark_level(env_id).layout.goals[goal_id]``.
    """

    trial_id: int  # opaque per-run index, unique within a run (incl. across envs)
    start_obs: npt.NDArray[np.uint8]  # (H, W, 3) first-person view at the start pose
    goal_obs: npt.NDArray[np.uint8]  # (H, W, 3) first-person view of the goal landmark


@dataclass(frozen=True)
class EvalTrial:
    """The full benchmark-internal record: the prompt plus the scoring ground truth.

    ``start_pose`` / ``goal_pose`` and ``goal_color`` are used only by the benchmark
    (to place the agent and to score); they are NOT part of :attr:`prompt` and so are
    not visible to a model unless it is an explicitly privileged baseline.

    ``goal_view_distance_m`` and ``goal_view_facing_cosine`` record how the selected
    camera view relates to the landmark for run-artifact debugging; they are likewise
    excluded from :attr:`prompt`.

    ``env_slot`` is the trial's local index within its env's trial list (0..N-1 where
    N = len(goals) * n_starts). Unlike ``trial_id`` (which is globally unique across a
    run and therefore depends on the position of this env in ``run.envs``), ``env_slot``
    is stable across ``run.envs`` reorderings and is what the harness uses to seed the
    per-trial noise rng — so noise streams applied to a given env are reproducible
    regardless of env order. Defaults to ``0`` for backwards-compatible hand-built
    trials; :func:`build_eval_data` always sets it.
    """

    env_id: str
    goal_id: int
    trial_id: int
    start_obs: npt.NDArray[np.uint8]  # (H, W, 3) first-person view at the start pose
    goal_obs: npt.NDArray[np.uint8]  # (H, W, 3) first-person view of the goal landmark
    start_pose: np.ndarray  # (4,) float32 [x, y, z, yaw]
    goal_pose: np.ndarray  # (4,) float32 [x, y, z, yaw] where goal_obs was captured
    goal_color: int
    env_slot: int = 0  # local index within this env's trial list; see class docstring
    goal_view_distance_m: float | None = None  # horizontal camera-to-landmark distance
    goal_view_facing_cosine: float | None = None  # None when camera and landmark coincide

    @property
    def prompt(self) -> EvalPrompt:
        """The image-only view of this trial that a model is allowed to see."""
        return EvalPrompt(
            trial_id=self.trial_id,
            start_obs=self.start_obs,
            goal_obs=self.goal_obs,
        )


_LevelT = TypeVar("_LevelT", bound=BenchmarkLevel)

EnvFactory = Callable[[_LevelT, DynamicsConfig], MazeEnvLike]


def _best_viewing_index(
    poses: np.ndarray,
    goal_position: np.ndarray,
    cell_size: float,
    min_distance: float = 0.0,
    height_tolerance: float | None = None,
    *,
    level: BenchmarkLevel | None = None,
) -> int:
    """Index of the trajectory pose that best views the goal landmark.

    Prefers frames that face the landmark (it must be in front), are near it, and sit
    at its height. Distance penalties are scaled by ``cell_size`` so the choice is
    env-scale-invariant. ``height_tolerance`` is optional so the seven legacy flat
    environments retain their exact selection behavior; authored stacked terrain
    supplies it to prevent an underpass frame from standing in for a deck view.

    Note: warpcraft forward direction is ``(sin(yaw), cos(yaw))`` — sign differs from
    eval.ken's ``(-sin(yaw), cos(yaw))`` (MuJoCo convention).
    """
    goal_xy = goal_position[:2]
    position = poses[:, :2].astype(np.float64)
    yaw = poses[:, 3].astype(np.float64)
    forward = np.stack([np.sin(yaw), np.cos(yaw)], axis=1)
    same_face = np.ones(len(poses), dtype=np.bool_)
    delta = goal_xy[None, :] - position if level is None else position_delta(level, position, goal_xy)
    distance = np.linalg.norm(delta, axis=1)
    cos_angle = np.sum(forward * (delta / np.maximum(distance, 1e-09)[:, None]), axis=1)
    height_gap = np.abs(poses[:, 2].astype(np.float64) - float(goal_position[2]))
    score = cos_angle - 0.5 * distance / cell_size - 0.5 * height_gap / cell_size
    in_front = cos_angle > 0.0
    same_level = (
        np.ones(len(poses), dtype=np.bool_) if height_tolerance is None else height_gap <= height_tolerance + 1e-06
    )
    unaliased = np.ones(len(poses), dtype=np.bool_)
    usable = same_level & same_face & unaliased
    if min_distance > 0.0:
        far_enough = distance >= min_distance
        eligible = in_front & far_enough & usable
        if not bool(np.any(eligible)):
            distance_count = int(np.count_nonzero(far_enough))
            height_count = int(np.count_nonzero(same_level))
            face_count = int(np.count_nonzero(same_face))
            unaliased_count = int(np.count_nonzero(unaliased))
            max_distance = float(np.max(distance)) if distance.size else float("nan")
            raise ValueError(
                f"no same-level trajectory frame both faces the goal and satisfies goal_obs_min_distance={min_distance:g} m ({distance_count}/{len(poses)} frames satisfy the distance; {height_count}/{len(poses)} match the goal elevation; {face_count}/{len(poses)} occupy the goal face; {unaliased_count}/{len(poses)} stand outside an aliased office view; maximum observed horizontal distance is {max_distance:g} m)"
            )
        return int(np.argmax(np.where(eligible, score, -np.inf)))
    eligible = in_front & usable
    if bool(np.any(eligible)):
        return int(np.argmax(np.where(eligible, score, -np.inf)))
    if bool(np.any(usable)):
        return int(np.argmax(np.where(usable, cos_angle, -np.inf)))
    raise ValueError("no trajectory frame matches the goal elevation")


def _canonical_goal_pose(level: BenchmarkLevel, goal_position: np.ndarray, min_distance: float = 0.0) -> np.ndarray:
    """Nearest navigable non-target viewpoint at the requested standoff, facing the goal.

    A zero minimum preserves the legacy target-center canonical pose exactly.
    """
    if min_distance == 0.0:
        return np.asarray([*goal_position[:3], 0.0], dtype=np.float32)
    cells = [cell for cell in navigable_cells(level) if cell not in level.target_cells]
    if not cells:
        raise ValueError("cannot select a canonical goal viewpoint: level has no navigable non-target cells")
    supports = np.asarray([cell_center(level, cell) for cell in cells], dtype=np.float64)
    delta = position_delta(level, supports[:, :2], goal_position[:2])
    distances = np.linalg.norm(delta, axis=1)
    height_gap = np.abs(supports[:, 2] - float(goal_position[2]))
    far_enough = distances >= min_distance
    if not bool(np.any(far_enough)):
        max_distance = float(np.max(distances))
        raise ValueError(
            f"no canonical navigable viewpoint satisfies goal_obs_min_distance={min_distance:g} m (maximum available horizontal distance is {max_distance:g} m)"
        )
    best_height_gap = float(np.min(height_gap[far_enough]))
    same_level = far_enough & np.isclose(height_gap, best_height_gap, atol=1e-06, rtol=0.0)
    index = int(np.argmin(np.where(same_level, distances, np.inf)))
    x, y, z = supports[index]
    yaw = math.atan2(float(delta[index, 0]), float(delta[index, 1]))
    return np.asarray([x, y, z, yaw], dtype=np.float32)


def _render_pose(env: MazeEnvLike, pose: tuple[float, float, float, float]) -> np.ndarray:
    env.teleport(x=pose[0], y=pose[1], z=pose[2], yaw=pose[3])
    return env.render()


def _goal_view_geometry(
    level: BenchmarkLevel,
    pose: np.ndarray,
    goal_position: np.ndarray,
) -> tuple[float, float | None]:
    """Horizontal standoff and facing cosine for run-artifact diagnostics."""
    delta = position_delta(level, pose[:2], goal_position[:2])
    distance = float(np.linalg.norm(delta))
    if distance <= 1e-9:
        return distance, None
    yaw = float(pose[3])
    forward = np.asarray([math.sin(yaw), math.cos(yaw)], dtype=np.float64)
    facing = float(np.clip(np.dot(forward, delta / distance), -1.0, 1.0))
    return distance, facing


def _trajectory_start_indices(
    poses: np.ndarray,
    requested_yaw_deg: float,
    tolerance_deg: float,
) -> np.ndarray:
    """Trajectory indices whose yaw is within a wrapped tolerance of the request."""
    requested = normalized_yaw_radians(requested_yaw_deg)
    residual = np.abs((poses[:, 3].astype(np.float64) - requested + math.pi) % math.tau - math.pi)
    candidates = np.flatnonzero(residual <= math.radians(tolerance_deg))
    if candidates.size:
        return candidates
    nearest = float(np.min(residual)) if residual.size else float("nan")
    raise ValueError(
        "no trajectory start observation satisfies "
        f"requested start yaw {requested_yaw_deg:g} deg with start_yaw_tolerance_deg={tolerance_deg:g}; "
        f"nearest available residual is {math.degrees(nearest):g} deg"
    )


def _sample_configured_start_yaw(
    rng: np.random.Generator,
    start_yaws_deg: tuple[float, ...] | None,
    start_yaw_range_deg: tuple[float, float] | None,
    *,
    unit_sample: float | None = None,
) -> tuple[float, int | None] | None:
    """Sample a configured yaw target and, for a discrete list, its choice index."""
    if start_yaws_deg is None and start_yaw_range_deg is None:
        return None
    unit = float(rng.random()) if unit_sample is None else unit_sample
    if start_yaws_deg is not None:
        choice = min(int(unit * len(start_yaws_deg)), len(start_yaws_deg) - 1)
        return float(start_yaws_deg[choice]), choice
    assert start_yaw_range_deg is not None
    low, high = start_yaw_range_deg
    return float(low + unit * (high - low)), None


def _trajectory_start_pools(
    poses: np.ndarray,
    start_yaws_deg: tuple[float, ...] | None,
    tolerance_deg: float,
) -> tuple[np.ndarray, ...] | None:
    """Precompute and validate every discrete-yaw trajectory candidate pool."""
    if start_yaws_deg is None:
        return None
    return tuple(_trajectory_start_indices(poses, yaw, tolerance_deg) for yaw in start_yaws_deg)


def build_eval_data(
    env_factory: EnvFactory[_LevelT],
    level: _LevelT,
    config: EvalDataConfig,
    dynamics: DynamicsConfig,
    *,
    env_id: str,
    training: TrainingData | None = None,
    id_offset: int = 0,
) -> list[EvalTrial]:
    """Build ``len(goals) * n_starts`` trials for ``level`` (empty goal list skips it).

    ``id_offset`` is the global trial-id base for this env (mirrors eval.ken's
    ``build_eval_data``): trials are numbered ``id_offset, id_offset + 1, …`` so ids
    stay unique when one run merges several envs. ``env_slot`` is the env-local index
    (0..N-1), stable across env reorderings — it seeds the per-trial eval-noise stream.

    When ``training`` is provided, trajectory modes (``start_strategy="trajectory"`` and
    ``goal_obs_source="trajectory"``) sample observations from the collected training
    trajectory. The study reads these images from the saved frames.

    When ``training`` is ``None`` and trajectory modes are requested, falls back
    gracefully to ``random_pose`` / ``canonical`` with a warning (preserves the existing
    oracle path which does not collect training data).
    """
    specs = goal_specs(level)
    if not config.goals:
        return []
    invalid = sorted({g for g in config.goals if not 0 <= g < len(specs)})
    if invalid:
        raise ValueError(f"eval goals {invalid} out of range for {env_id!r}: {len(specs)} goals available")
    nav = [c for c in navigable_cells(level) if c not in level.target_cells]
    start_strategy = config.start_strategy
    goal_obs_source = config.goal_obs_source
    if training is None:
        if start_strategy == "trajectory":
            warnings.warn(
                f"[{env_id}] start_strategy='trajectory' requested but training=None; falling back to 'random_pose'.",
                stacklevel=2,
            )
            start_strategy = "random_pose"
        if goal_obs_source == "trajectory":
            warnings.warn(
                f"[{env_id}] goal_obs_source='trajectory' requested but training=None; falling back to 'canonical'.",
                stacklevel=2,
            )
            goal_obs_source = "canonical"
    trajectory_start_pools = None
    if start_strategy == "trajectory" and training is not None:
        trajectory_start_pools = _trajectory_start_pools(
            training.poses, config.start_yaws_deg, config.start_yaw_tolerance_deg
        )
    rng = np.random.default_rng(config.seed)
    needs_render = start_strategy == "random_pose" or goal_obs_source == "canonical"
    env = env_factory(level, dynamics) if needs_render else None
    trials: list[EvalTrial] = []
    try:
        if env is not None:
            env.reset()
        for goal_index in config.goals:
            gx, gy, gz = cell_center(level, level.target_cells[goal_index])
            goal_position = np.array([gx, gy, gz], dtype=np.float64)
            if goal_obs_source == "canonical":
                assert env is not None
                try:
                    goal_pose = _canonical_goal_pose(level, goal_position, config.goal_obs_min_distance)
                except ValueError as exc:
                    raise ValueError(
                        f"cannot select canonical goal observation for goal {goal_index} in {env_id!r}: {exc}"
                    ) from exc
                goal_obs = _render_pose(
                    env, (float(goal_pose[0]), float(goal_pose[1]), float(goal_pose[2]), float(goal_pose[3]))
                )
            else:
                assert training is not None
                try:
                    idx = _best_viewing_index(
                        training.poses,
                        goal_position,
                        float(level.cell_scale),
                        config.goal_obs_min_distance,
                        height_tolerance=None,
                        level=level,
                    )
                except ValueError as exc:
                    raise ValueError(
                        f"cannot select trajectory goal observation for goal {goal_index} in {env_id!r}: {exc}"
                    ) from exc
                goal_pose = training.poses[idx].copy()
                goal_obs = training.frames[idx].copy()
            goal_view_distance_m, goal_view_facing_cosine = _goal_view_geometry(level, goal_pose, goal_position)
            for _ in range(config.n_starts):
                if start_strategy == "random_pose":
                    assert env is not None
                    cell = nav[int(rng.integers(len(nav)))]
                    cx, cy, cz = cell_center(level, cell)
                    sampled_yaw = float(rng.uniform(-np.pi, np.pi))
                    configured = _sample_configured_start_yaw(
                        rng,
                        config.start_yaws_deg,
                        config.start_yaw_range_deg,
                        unit_sample=(sampled_yaw + math.pi) / math.tau,
                    )
                    yaw = sampled_yaw if configured is None else normalized_yaw_radians(configured[0])
                    start_pose = np.array([cx, cy, cz, yaw], dtype=np.float32)
                    start_obs = _render_pose(env, (cx, cy, cz, yaw))
                else:
                    assert training is not None
                    configured = _sample_configured_start_yaw(rng, config.start_yaws_deg, config.start_yaw_range_deg)
                    if configured is None:
                        idx = int(rng.integers(len(training)))
                    else:
                        requested_yaw_deg, choice = configured
                        if choice is None:
                            candidates = _trajectory_start_indices(
                                training.poses, requested_yaw_deg, config.start_yaw_tolerance_deg
                            )
                        else:
                            assert trajectory_start_pools is not None
                            candidates = trajectory_start_pools[choice]
                        idx = int(candidates[int(rng.integers(len(candidates)))])
                    start_pose = training.poses[idx].copy()
                    start_obs = training.frames[idx].copy()
                env_slot = len(trials)
                trials.append(
                    EvalTrial(
                        env_id=env_id,
                        goal_id=goal_index,
                        trial_id=id_offset + env_slot,
                        start_obs=start_obs.copy(),
                        goal_obs=goal_obs.copy(),
                        start_pose=start_pose,
                        goal_pose=goal_pose.copy(),
                        goal_color=goal_index,
                        env_slot=env_slot,
                        goal_view_distance_m=goal_view_distance_m,
                        goal_view_facing_cosine=goal_view_facing_cosine,
                    )
                )
    finally:
        if env is not None:
            env.close()
    return trials
