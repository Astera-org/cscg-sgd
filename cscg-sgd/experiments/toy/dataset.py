"""The two symbolic rooms: random walks for training, validation, test, calibration and navigation, and the true poses, used only by the evaluator."""
from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import numpy as np
from common import write_json

from cogmap_repro.rooms import EMPTY_ROOM_OBSERVATIONS, ROOM_OBSERVATIONS, _step_in_room


def dynamics(task):
    grid = {"four_color": ROOM_OBSERVATIONS,
            "empty_room": EMPTY_ROOM_OBSERVATIONS}[task].copy()
    h, w = grid.shape
    headings = 4
    n_actions = 3
    n_states = h * w * headings
    successor = np.empty((n_states, n_actions), dtype=np.int32)
    emission = np.repeat(grid.reshape(-1), headings)
    positions = np.array([(r, c, d) for r in range(h) for c in range(w)
                          for d in range(headings)], dtype=np.int32)
    for state, (r, c, d) in enumerate(positions):
        for a in range(n_actions):
            nr, nc, nd, _ = _step_in_room(int(r), int(c), int(d), a, height=h, width=w)
            successor[state, a] = (nr * w + nc) * headings + nd
    return grid, successor, emission, positions


def walk(successor, emission, lengths, seed):
    """Random walks with uniformly random actions and starts."""
    rng = np.random.default_rng(seed)
    n_actions = successor.shape[1]
    if len(lengths) == 1:
        assert len(lengths) == 1
        actions = rng.integers(0, n_actions, size=(1, lengths[0]), dtype=np.int32)[0]
        cell = int(rng.integers(0, len(emission) // 4, size=1, dtype=np.int32)[0])
        direction = int(rng.integers(0, 4, size=1, dtype=np.int32)[0])
        initials = [4 * cell + direction]
    else:
        actions = rng.integers(0, n_actions, size=sum(lengths), dtype=np.int32)
        initials = rng.integers(0, len(emission), size=len(lengths), dtype=np.int32)
    states = np.empty(sum(lengths), dtype=np.int32)
    offset = 0
    for initial, length in zip(initials, lengths, strict=True):
        state = int(initial)
        for i in range(offset, offset + length):
            states[i] = state
            state = int(successor[state, actions[i]])
        offset += length
    return {"observations": emission[states], "actions": actions, "states": states,
            "lengths": np.asarray(lengths, dtype=np.int32)}


def shortest_distances(successor):
    n_states = len(successor)
    distances = np.full((n_states, n_states), -1, dtype=np.int32)
    for source in range(n_states):
        distances[source, source] = 0
        queue = deque([source])
        while queue:
            current = queue.popleft()
            for destination in successor[current]:
                if distances[source, destination] < 0:
                    distances[source, destination] = distances[source, current] + 1
                    queue.append(int(destination))
    assert np.all(distances >= 0)
    return distances


def make_dataset(task, destination, train_seed=42):
    """Generate an independent training walk while holding the evaluation sets fixed."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    grid, successor, emission, positions = dynamics(task)
    lengths = {"train": [400000],
               "validation": [60000],
               "test": [400000],
               "calibration": [10000] * 4}
    seeds = {"train": train_seed, "validation": 60000, "test": 70000, "calibration": 80000}
    for split, split_lengths in lengths.items():
        data = walk(successor, emission, split_lengths, seeds[split])
        # Training never loads the poses, kept in this separate file.
        np.savez_compressed(destination / f"{split}.npz",
                            **{k: v for k, v in data.items() if k != "states"})
        np.savez_compressed(destination / f"{split}_truth.npz", states=data["states"])
    histories = walk(successor, emission, [64] * 128, 90000)
    history_states = histories["states"].reshape(128, 64)
    history_observations = histories["observations"].reshape(128, 64)
    history_actions = histories["actions"].reshape(128, 64)
    start = history_states[0::2, -1]
    goal = history_states[1::2, -1]
    keep = start != goal
    np.savez_compressed(destination / "navigation.npz",
                        start_observations=history_observations[0::2][keep],
                        start_actions=history_actions[0::2][keep],
                        goal_observations=history_observations[1::2][keep],
                        goal_actions=history_actions[1::2][keep])
    np.savez_compressed(destination / "navigation_truth.npz", start=start[keep], goal=goal[keep])
    np.savez_compressed(destination / "world_truth.npz", grid=grid, successor=successor,
                        emission=emission, positions=positions,
                        shortest_distances=shortest_distances(successor))
    record = {"task": task, "seeds": seeds | {"navigation": 90000}, "lengths": lengths,
              "n_observations": int(emission.max()) + 1, "n_actions": int(successor.shape[1]),
              "true_states": len(emission), "navigation_trials": int(keep.sum()),
              "action_convention": "actions[t] leaves observations[t]; the final action of each walk is unused"}
    write_json(destination / "dataset.json", record)
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["four_color", "empty_room"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--train-seed", type=int, default=42, help="seed of the training walk (data replicates)")
    args = p.parse_args()
    print(make_dataset(args.task, args.output, args.train_seed))
