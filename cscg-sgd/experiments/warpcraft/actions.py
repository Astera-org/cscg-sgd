"""Discrete action IDs, their physical controls and the uniform walk policy."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

FORWARD = 0

TURN_LEFT = 1

TURN_RIGHT = 2


@dataclass(frozen=True)
class Control:
    """One planned command: forward displacement and yaw delta in physical units."""

    v_forward: float
    v_turn: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.v_forward):
            raise ValueError(f"v_forward must be finite, got {self.v_forward!r}")
        if self.v_forward < 0.0:
            raise ValueError(f"v_forward must be >= 0, got {self.v_forward!r}")
        if not math.isfinite(self.v_turn):
            raise ValueError(f"v_turn must be finite, got {self.v_turn!r}")


PolicyFn = Callable[[np.ndarray, np.random.Generator], int]


def uniform_random_walk() -> PolicyFn:
    """Uniformly sample forward / turn-left / turn-right each step."""

    def policy(observation: np.ndarray, rng: np.random.Generator) -> int:
        del observation
        return int(rng.integers(3))

    return policy
