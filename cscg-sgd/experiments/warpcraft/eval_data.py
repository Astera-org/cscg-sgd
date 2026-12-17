"""Select navigation starts and goal views from the recorded walks."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .collect import TrainingData
from .config import EvalDataConfig, normalized_yaw_radians
from .levels import (
    BenchmarkLevel,
    cell_center,
    position_delta,
)


@dataclass(frozen=True)
class EvalPrompt:
    """The planner receives a trial number and two images without their poses."""

    trial_id: int
    start_obs: npt.NDArray[np.uint8]  # (H, W, 3) first-person view at the start pose
    goal_obs: npt.NDArray[np.uint8]  # (H, W, 3) first-person view of the goal landmark


@dataclass(frozen=True)
class EvalTrial:
    """Start and goal views with their true poses for placement and scoring.

    The trial's index within this room (env_slot) determines its noise streams.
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


def _best_viewing_index(
    poses: np.ndarray,
    goal_position: np.ndarray,
    cell_size: float,
    min_distance: float = 0.0,
) -> int:
    """Prefer nearby views facing the landmark, subject to the minimum distance."""
    goal_xy = goal_position[:2]
    position = poses[:, :2].astype(np.float64)
    yaw = poses[:, 3].astype(np.float64)
    forward = np.stack([np.sin(yaw), np.cos(yaw)], axis=1)
    delta = position_delta(position, goal_xy)
    distance = np.linalg.norm(delta, axis=1)
    cos_angle = np.sum(forward * (delta / np.maximum(distance, 1e-09)[:, None]), axis=1)
    height_gap = np.abs(poses[:, 2].astype(np.float64) - float(goal_position[2]))
    score = cos_angle - 0.5 * distance / cell_size - 0.5 * height_gap / cell_size
    in_front = cos_angle > 0.0
    if min_distance > 0.0:
        far_enough = distance >= min_distance
        eligible = in_front & far_enough
        if not bool(np.any(eligible)):
            raise ValueError(f"No trajectory view faces the goal from at least {min_distance:g} m away.")
        return int(np.argmax(np.where(eligible, score, -np.inf)))
    eligible = in_front
    if bool(np.any(eligible)):
        return int(np.argmax(np.where(eligible, score, -np.inf)))
    return int(np.argmax(cos_angle))


def _goal_view_geometry(
    pose: np.ndarray,
    goal_position: np.ndarray,
) -> tuple[float, float | None]:
    """Horizontal standoff and facing cosine for run-artifact diagnostics."""
    delta = position_delta(pose[:2], goal_position[:2])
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
) -> tuple[float, int | None] | None:
    """Sample a configured yaw target and, for a discrete list, its choice index."""
    if start_yaws_deg is None and start_yaw_range_deg is None:
        return None
    unit = float(rng.random())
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
    level: BenchmarkLevel,
    config: EvalDataConfig,
    *,
    env_id: str,
    training: TrainingData,
) -> list[EvalTrial]:
    """Select one view per goal and sample starting frames in trial order."""
    goal_count = len(level.target_cells)
    if not config.goals:
        return []
    invalid = sorted({g for g in config.goals if not 0 <= g < goal_count})
    if invalid:
        raise ValueError(f"eval goals {invalid} out of range for {env_id!r}: {goal_count} goals available")
    trajectory_start_pools = _trajectory_start_pools(
        training.poses, config.start_yaws_deg, config.start_yaw_tolerance_deg
    )
    rng = np.random.default_rng(config.seed)
    trials: list[EvalTrial] = []
    for goal_index in config.goals:
        gx, gy, gz = cell_center(level, level.target_cells[goal_index])
        goal_position = np.array([gx, gy, gz], dtype=np.float64)
        try:
            idx = _best_viewing_index(
                training.poses,
                goal_position,
                float(level.cell_scale),
                config.goal_obs_min_distance,
            )
        except ValueError as exc:
            raise ValueError(
                f"cannot select trajectory goal observation for goal {goal_index} in {env_id!r}: {exc}"
            ) from exc
        goal_pose = training.poses[idx].copy()
        goal_obs = training.frames[idx].copy()
        goal_view_distance_m, goal_view_facing_cosine = _goal_view_geometry(goal_pose, goal_position)
        for _ in range(config.n_starts):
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
                    trial_id=env_slot,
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
    return trials
