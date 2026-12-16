from __future__ import annotations

from dataclasses import dataclass
from math import pi

import numpy as np
import numpy.typing as npt

from .actions import (
    FORWARD,
    TURN_LEFT,
    TURN_RIGHT,
    uniform_random_walk,
)
from .config import DynamicsConfig, TrainDataConfig, normalized_yaw_radians
from .env_adapter import discrete_control
from .levels import BenchmarkLevel, Cell, navigable_cells


@dataclass(frozen=True)
class WalkPlan:
    """Fully precomputed, shard-independent walk specs.

    Attributes:
        start_cells: Navigable maze cell ``(row, col)`` per walk, length ``n_walks``.
        start_yaws: Initial heading in radians, shape ``(n_walks,)``, dtype float32.
        action_matrix: Discrete action ids (FORWARD=0/TURN_LEFT=1/TURN_RIGHT=2),
            shape ``(n_walks, steps_per_walk)``, dtype int32.
        control_matrix: Issued nominal controls ``[forward displacement, yaw delta
            radians]``, shape
            ``(n_walks, steps_per_walk, 2)``, dtype float32.
        fallback_actions: Turn issued instead of a planned FORWARD that would touch
            a wall, same shape as ``action_matrix``; ``None`` for policies that
            ignore the pose.
        fallback_controls: Nominal controls of ``fallback_actions``, same shape as
            ``control_matrix``; ``None`` exactly when ``fallback_actions`` is.
    """

    start_cells: tuple[Cell, ...]
    start_yaws: npt.NDArray[np.float32]
    action_matrix: npt.NDArray[np.int32]
    control_matrix: npt.NDArray[np.float32]
    fallback_actions: npt.NDArray[np.int32] | None = None
    fallback_controls: npt.NDArray[np.float32] | None = None


def _nominal_controls(
    actions: npt.NDArray[np.int32],
    forward_magnitudes: npt.NDArray[np.float64],
    turn_magnitudes: npt.NDArray[np.float64],
) -> npt.NDArray[np.float32]:
    """One-axis ``[forward, yaw delta]`` controls, shape ``(steps, 2)``."""
    controls = np.zeros((actions.shape[0], 2), dtype=np.float32)
    controls[:, 0] = np.where(actions == FORWARD, forward_magnitudes, 0.0)
    controls[:, 1] = np.where(
        actions == TURN_LEFT,
        -turn_magnitudes,
        np.where(actions == TURN_RIGHT, turn_magnitudes, 0.0),
    )
    return controls


def precompute_walks(
    level: BenchmarkLevel,
    train: TrainDataConfig,
    *,
    dynamics: DynamicsConfig | None = None,
) -> WalkPlan:
    """Precompute all walk plans deterministically on CPU.

    Derives ``(start_cell, start_yaw, action_matrix, control_matrix)`` for each walk
    from a child seed spawned by
    ``numpy.random.SeedSequence(train.seed).spawn(train.n_walks)``. The per-walk plan
    depends only on its own child seed, so any contiguous shard of walks produces
    byte-identical rows — splitting across GPUs is safe. Configured yaw choices or
    ranges reuse the legacy continuous-yaw draw as a unit-interval quantile,
    preserving the seeded action stream.

    Both collection modes retain categorical actions and materialize one-axis
    physical controls. Discrete collection maps categories to the fixed dynamics
    magnitudes. Continuous collection first generates the same full categorical
    stream, then samples forward and turn magnitudes from the train ranges. Sampling
    magnitudes after categories keeps action ids identical when switching modes.

    Args:
        level: Maze level from which navigable cells are drawn.
        train: Collection config (``n_walks``, ``steps_per_walk``, ``policy``, ``seed``).
        dynamics: Physical magnitudes for discrete controls. ``None`` uses the
            default :class:`DynamicsConfig` for compatibility with existing callers.

    Returns:
        A :class:`WalkPlan` with starts, categorical actions, and nominal controls.

    Raises:
        ValueError: If ``train.policy`` is unknown.
    """
    if train.policy != "uniform_random_walk":
        raise ValueError("The study requires uniform_random_walk.")
    factory = uniform_random_walk
    cells = navigable_cells(level)
    n_cells = len(cells)

    children = np.random.SeedSequence(train.seed).spawn(train.n_walks)

    start_cells_list: list[Cell] = []
    start_yaws_list: list[float] = []
    effective_dynamics = dynamics if dynamics is not None else DynamicsConfig()
    discrete_controls = (
        tuple(discrete_control(action, effective_dynamics) for action in (FORWARD, TURN_LEFT, TURN_RIGHT))
        if train.control_mode == "discrete"
        else None
    )

    # Pre-allocate action/control matrices; fill row by row.
    action_matrix = np.empty((train.n_walks, train.steps_per_walk), dtype=np.int32)
    control_matrix = np.zeros((train.n_walks, train.steps_per_walk, 2), dtype=np.float32)

    # Dummy pose — obs-independent policies ignore the pose entirely.
    dummy_pose = np.zeros(4, dtype=np.float32)

    for i in range(train.n_walks):
        rng = np.random.default_rng(children[i])
        # Fixed draw order: start_cell → start_yaw → action stream.
        cell_idx = int(rng.integers(n_cells))
        start_cells_list.append(cells[cell_idx])
        sampled_start_yaw = float(rng.uniform(-pi, pi))
        # Reuse the legacy continuous-yaw draw rather than consuming another random
        # number. This changes only the physical heading, not the actions that follow.
        if train.start_yaws_deg is not None:
            unit = (sampled_start_yaw + pi) / (2.0 * pi)
            index = min(int(unit * len(train.start_yaws_deg)), len(train.start_yaws_deg) - 1)
            start_yaw = normalized_yaw_radians(train.start_yaws_deg[index])
        elif train.start_yaw_range_deg is not None:
            low, high = train.start_yaw_range_deg
            unit = (sampled_start_yaw + pi) / (2.0 * pi)
            start_yaw = normalized_yaw_radians(low + unit * (high - low))
        else:
            start_yaw = sampled_start_yaw
        start_yaws_list.append(start_yaw)

        policy = factory()
        for step in range(train.steps_per_walk):
            action_id = int(policy(dummy_pose, rng))
            if action_id not in (FORWARD, TURN_LEFT, TURN_RIGHT):
                raise ValueError(f"Policy returned unknown discrete action id {action_id!r}.")
            action_matrix[i, step] = action_id

        if train.control_mode == "continuous":
            assert train.forward_distance_range is not None
            assert train.turn_magnitude_range_deg is not None
            forward_low, forward_high = train.forward_distance_range
            turn_low_deg, turn_high_deg = train.turn_magnitude_range_deg
            # Draw both magnitude streams unconditionally after the complete action
            # stream. Mode changes therefore cannot perturb categorical actions, and
            # action-category changes cannot shift later magnitudes.
            forward_magnitudes = rng.uniform(
                forward_low,
                forward_high,
                size=train.steps_per_walk,
            )
            turn_magnitudes = np.deg2rad(
                rng.uniform(
                    turn_low_deg,
                    turn_high_deg,
                    size=train.steps_per_walk,
                )
            )
        else:
            assert discrete_controls is not None
            forward_magnitudes = np.full(train.steps_per_walk, discrete_controls[FORWARD].v_forward)
            turn_magnitudes = np.full(train.steps_per_walk, discrete_controls[TURN_RIGHT].v_turn)

        control_matrix[i] = _nominal_controls(action_matrix[i], forward_magnitudes, turn_magnitudes)

    return WalkPlan(
        start_cells=tuple(start_cells_list),
        start_yaws=np.array(start_yaws_list, dtype=np.float32),
        action_matrix=action_matrix,
        control_matrix=control_matrix,
    )
