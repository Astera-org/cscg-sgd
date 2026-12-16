"""Generate random-walk data for simple rectangular rooms."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

ACTION_FORWARD = np.int32(0)
ACTION_LEFT = np.int32(1)
ACTION_RIGHT = np.int32(2)
N_ACTIONS = 3

DIRECTION_DELTAS = np.asarray(
    [
        [-1, 0],
        [0, 1],
        [1, 0],
        [0, -1],
    ],
    dtype=np.int32,
)
N_DIRECTIONS = int(DIRECTION_DELTAS.shape[0])

ROOM_OBSERVATIONS = np.asarray(
    [
        [1, 2, 3, 0, 3, 1, 1, 1],
        [1, 1, 3, 2, 3, 2, 3, 1],
        [1, 1, 2, 0, 1, 2, 1, 0],
        [0, 2, 1, 1, 3, 0, 0, 2],
        [3, 3, 1, 0, 1, 0, 3, 0],
        [2, 1, 2, 3, 3, 3, 2, 0],
    ],
    dtype=np.int32,
)

HEIGHT, WIDTH = ROOM_OBSERVATIONS.shape
N_COLORS = int(ROOM_OBSERVATIONS.max()) + 1

EMPTY_ROOM_OBSERVATIONS = np.asarray(
    [
        [1, 5, 5, 5, 5, 5, 5, 2],
        [7, 0, 0, 0, 0, 0, 0, 8],
        [7, 0, 0, 0, 0, 0, 0, 8],
        [7, 0, 0, 0, 0, 0, 0, 8],
        [7, 0, 0, 0, 0, 0, 0, 8],
        [3, 6, 6, 6, 6, 6, 6, 4],
    ],
    dtype=np.int32,
)

EMPTY_ROOM_N_COLORS = int(EMPTY_ROOM_OBSERVATIONS.max()) + 1


def _position_from_state(state: int, width: int = WIDTH) -> tuple[int, int]:
    return divmod(state, width)


def _step_in_room(
    row: int,
    col: int,
    direction: int,
    action: int,
    *,
    height: int,
    width: int,
) -> tuple[int, int, int, bool]:
    if action == int(ACTION_LEFT):
        return row, col, (direction - 1) % N_DIRECTIONS, False
    if action == int(ACTION_RIGHT):
        return row, col, (direction + 1) % N_DIRECTIONS, False
    if action != int(ACTION_FORWARD):
        raise ValueError(f"Unknown action {action}.")

    dr, dc = DIRECTION_DELTAS[direction]
    next_row = row + int(dr)
    next_col = col + int(dc)
    blocked = not (0 <= next_row < height and 0 <= next_col < width)
    if blocked:
        return row, col, direction, True
    return next_row, next_col, direction, False


def step(
    row: int,
    col: int,
    direction: int,
    action: int,
) -> tuple[int, int, int, bool]:
    """Apply one action and return ``(row, col, direction, blocked)``."""
    return _step_in_room(row, col, direction, action, height=HEIGHT, width=WIDTH)


def _generate_walks_for_room(
    *,
    room_observations: NDArray[np.int32],
    steps: int,
    num_walks: int = 1,
    seed: int = 0,
) -> dict[str, NDArray[np.generic]]:
    if steps < 0:
        raise ValueError("steps must be nonnegative.")
    if num_walks <= 0:
        raise ValueError("num_walks must be positive.")

    height, width = room_observations.shape
    rng = np.random.default_rng(seed)
    actions = rng.integers(0, N_ACTIONS, size=(num_walks, steps), dtype=np.int32)
    positions = np.empty((num_walks, steps, 2), dtype=np.int32)
    observations = np.empty((num_walks, steps), dtype=np.int32)

    n_states = height * width
    initial_states = rng.integers(0, n_states, size=num_walks, dtype=np.int32)
    initial_directions = rng.integers(0, N_DIRECTIONS, size=num_walks, dtype=np.int32)

    for walk_index in range(num_walks):
        row, col = _position_from_state(int(initial_states[walk_index]), width)
        direction = int(initial_directions[walk_index])

        for time_index in range(steps):
            positions[walk_index, time_index] = (row, col)
            observations[walk_index, time_index] = room_observations[row, col]

            row, col, direction, _ = _step_in_room(
                row,
                col,
                direction,
                int(actions[walk_index, time_index]),
                height=height,
                width=width,
            )

    return {
        "actions": actions,
        "positions": positions,
        "observations": observations,
    }


def generate_random_walks(
    *,
    steps: int,
    num_walks: int = 1,
    seed: int = 0,
) -> dict[str, NDArray[np.generic]]:
    """Generate uniform random walks in the four-color room."""
    return _generate_walks_for_room(
        room_observations=ROOM_OBSERVATIONS,
        steps=steps,
        num_walks=num_walks,
        seed=seed,
    )


def generate_empty_room_walks(
    *,
    steps: int,
    num_walks: int = 1,
    seed: int = 0,
) -> dict[str, NDArray[np.generic]]:
    """Generate uniformly random action sequences in the empty room."""
    return _generate_walks_for_room(
        room_observations=EMPTY_ROOM_OBSERVATIONS,
        steps=steps,
        num_walks=num_walks,
        seed=seed,
    )
