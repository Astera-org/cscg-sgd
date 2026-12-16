"""Generate the empty-room queue for the Adam epsilon study."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOY = ROOT.parent / "cscg-sgd" / "experiments" / "toy"
sys.path.insert(0, str(TOY))
from make_queues import SGD_P1, SOFTMAX_OURS, WALKS, run

SOFTMAX_EPSILONS = [1e-10, 1e-12, 1e-16]
SQUARE_EPSILONS = [1e-16]


def main():
    runs = []
    for k in WALKS:
        data = dict(dataset_id=f"empty_room-d{k}")
        for eps in SOFTMAX_EPSILONS:
            runs.append(run("final", "empty_room", k, SOFTMAX_OURS | dict(learning_rate=0.25, adam_eps=eps) | data,
                            f"rep-softmax-ours-eps{eps:g}-d{k}"))
        for eps in SQUARE_EPSILONS:
            runs.append(run("final", "empty_room", k, SGD_P1 | dict(adam_eps=eps) | data, f"rep-sgd-p1-eps{eps:g}-d{k}"))
    out = ROOT / "experiments" / "queues" / "empty_room_eps.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"runs": runs}, indent=1) + "\n")
    print(out, len(runs), "runs")


if __name__ == "__main__":
    main()
