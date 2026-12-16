"""Navigation of the true (exact) world model through the same evaluator and policy as the learned models: separates map quality from localization/planning limits of the task bank."""
import json
import sys
from pathlib import Path

import numpy as np
from evaluate import navigation

root, out = Path(sys.argv[1]), Path(sys.argv[2])
records = {}
for task in ("four_color", "empty_room"):
    folder = root / task
    world = dict(np.load(folder / "world_truth.npz"))
    emission, successor = world["emission"], world["successor"]
    permutation = np.argsort(emission, kind="stable")
    inverse = np.argsort(permutation)
    clones = np.bincount(emission).astype(np.int32)
    T = np.zeros((successor.shape[1], len(emission), len(emission)), dtype=np.float32)
    for z, s in enumerate(permutation):
        for action, destination in enumerate(successor[s]):
            T[action, z, inverse[destination]] = 1
    pi = np.full(len(emission), 1 / len(emission), dtype=np.float32)
    metrics, trials, _ = navigation(T, pi, clones, np.load(folder / "navigation.npz"),
                                    np.load(folder / "navigation_truth.npz"), world, 192)
    records[task] = metrics
    print(task, metrics, flush=True)
out.write_text(json.dumps(records, indent=1))
