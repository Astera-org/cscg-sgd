from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt

from .analysis import ENVIRONMENTS


def validate_room(name: str) -> None:
    if name not in ENVIRONMENTS:
        raise KeyError(f"Unknown WarpCraft environment {name!r}. Choose from {ENVIRONMENTS}.")


@dataclass(frozen=True)
class GoalSpec:
    """A goal landmark: its index in the level, world position, and palette color."""

    index: int
    position: np.ndarray  # (3,) float64 world xyz
    color: int


_WALL_OLD_MIN, _WALL_OLD_MAX = ord("0"), ord("8")

WALL_NEW_MIN, WALL_NEW_MAX = ord("a"), ord("t")

FLOOR, TARGET = ord(" "), ord("G")

CELL_SCALE = 2

FLOOR_Z = 7

EYE_HEIGHT = 1.1

_WORLD_XY = 64

_PLAYER_Z = float(FLOOR_Z + 1)  # 8.0 — matches env's compute_maze_cell_center


@dataclass(frozen=True)
class MazeLevel:
    grid: npt.NDArray[np.uint8]  # (grid_side, grid_side) ASCII codes
    grid_origin: tuple[int, int]  # (origin_x, origin_y) voxel coords
    spawn_cell: tuple[int, int]  # (row, col)
    target_cells: tuple[tuple[int, int], ...]  # (row, col) per goal index
    cell_scale: int = CELL_SCALE
    floor_z: float = float(FLOOR_Z)
    eye_height: float = EYE_HEIGHT


Cell = tuple[int, int]

BenchmarkLevel = MazeLevel


def bank_path(name: str) -> Path:
    """Resolve a level name to its packaged bank NPZ under ``maps/``."""
    validate_room(name)
    return Path(__file__).parent / "maps" / f"{name}.npz"


def load_benchmark_level(name: str, bank_override: str | Path | None = None) -> BenchmarkLevel:
    """Load the square room or T-maze layout."""
    if bank_override is None:
        return load_maze_level(bank_path(name))
    validate_room(name)
    return load_maze_level(bank_override)


def _is_wall(code: int) -> bool:
    # Accept both old-encoding walls ('0'-'8') and new-encoding walls ('a'-'t').
    return (_WALL_OLD_MIN <= code <= _WALL_OLD_MAX) or (WALL_NEW_MIN <= code <= WALL_NEW_MAX)


def load_maze_level(bank_path: str | Path) -> MazeLevel:
    grid = np.load(Path(bank_path))["layouts"][0].astype(np.uint8)
    targets = tuple((int(r), int(c)) for r, c in zip(*np.where(grid == TARGET)))
    spawn = _first_floor_cell(grid, targets)
    # Centre the grid in the world: matches env's compute_maze_cell_center formula.
    grid_span = int(grid.shape[0]) * CELL_SCALE
    origin = (_WORLD_XY - grid_span) // 2
    return MazeLevel(grid=grid, grid_origin=(origin, origin), spawn_cell=spawn, target_cells=targets)


def _first_floor_cell(grid: npt.NDArray[np.uint8], targets: tuple[tuple[int, int], ...]) -> tuple[int, int]:
    side = grid.shape[0]
    for r in range(1, side - 1):
        for c in range(1, side - 1):
            if grid[r, c] == FLOOR and (r, c) not in targets:
                return (r, c)
    raise ValueError("maze has no free floor cell for spawn")


def _passable(grid: npt.NDArray[np.uint8], cell: tuple[int, int]) -> bool:
    r, c = cell
    if not (0 <= r < grid.shape[0] and 0 <= c < grid.shape[1]):
        return False
    return not _is_wall(int(grid[r, c]))  # floor or target


def position_delta(level: BenchmarkLevel, before: npt.ArrayLike, after: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Return local ``after - before`` for a single realized transition.

    Inputs follow NumPy broadcasting and may contain either XY or XYZ positions.
    """
    delta = np.asarray(after, dtype=np.float64) - np.asarray(before, dtype=np.float64)
    if delta.ndim == 0 or delta.shape[-1] < 2:
        raise ValueError(f"positions must end in at least two coordinates, got shape {delta.shape}")
    return delta


def position_distance(level: BenchmarkLevel, before: npt.ArrayLike, after: npt.ArrayLike) -> float:
    """Position distance under the level's topology."""
    return float(np.linalg.norm(position_delta(level, before, after)))


def _neighbors(level: BenchmarkLevel, cell: Cell) -> tuple[Cell, ...]:
    r, c = cast(tuple[int, int], cell)
    result: list[Cell] = []
    for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
        candidate = (nr, nc)
        if candidate != (r, c) and candidate not in result and _passable(level.grid, candidate):
            result.append(candidate)
    return tuple(result)


def navigable_cells(level: BenchmarkLevel) -> tuple[Cell, ...]:
    seen: set[Cell] = set()
    queue: deque[Cell] = deque([level.spawn_cell])
    seen.add(level.spawn_cell)
    while queue:
        current = queue.popleft()
        for candidate in _neighbors(level, current):
            if candidate not in seen:
                seen.add(candidate)
                queue.append(candidate)
    return tuple(sorted(seen))


def cell_center(level: BenchmarkLevel, cell: Cell) -> tuple[float, float, float]:
    row, col = cast(tuple[int, int], cell)
    ox, oy = level.grid_origin
    x = float(ox + col * level.cell_scale + 1)
    y = float(oy + row * level.cell_scale + 1)
    z = _PLAYER_Z
    return (x, y, z)


def goal_specs(level: BenchmarkLevel) -> list[GoalSpec]:
    specs: list[GoalSpec] = []
    for index, cell in enumerate(level.target_cells):
        x, y, z = cell_center(level, cell)
        specs.append(GoalSpec(index=index, position=np.array([x, y, z], dtype=np.float64), color=index))
    return specs
