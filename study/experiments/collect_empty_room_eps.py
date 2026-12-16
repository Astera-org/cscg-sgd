"""Collect the empty-room epsilon runs (queues/empty_room_eps.json) into data/empty_room_eps.json."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "experiments" / "queues" / "empty_room_eps.json"
BENCHMARK = ROOT.parent / "cscg-sgd" / "data" / "toy" / "runs.json"
METRICS = ["validation_nll_bps", "test_nll_bps", "successor_accuracy", "navigation_success", "active_states",
           "state_coverage", "edge_f1"]


def record(config, metrics, training):
    return {"run_id": config["run_id"], "dataset_id": config["dataset_id"],
            "walk": int(config["dataset_id"].rsplit("d", 1)[1]), "method": config["method"],
            "coordinates": "square" if config["method"] == "cscg_sgd" else "softmax",
            "learning_rate": config["learning_rate"], "adam_eps": config.get("adam_eps", 1e-8),
            "init_tau": config["init_tau"], "n_steps": config["n_steps"], "schedule": config["schedule"],
            "training_s": training["training_s"]} | {k: metrics[k] for k in METRICS}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--output", type=Path, default=ROOT / "data" / "empty_room_eps.json")
    args = ap.parse_args()
    runs = []
    for config in json.loads(QUEUE.read_text())["runs"]:
        folder = args.root / "runs" / config["run_id"]
        run = json.loads((folder / "run.json").read_text())
        runs.append(record(config, run["metrics"], json.loads((folder / "training.json").read_text())))
    baselines = [record(r["config"], r["metrics"], r["training"]) for r in json.loads(BENCHMARK.read_text())["runs"]
                 if r["config"]["method"] in ("gradcscg_adapted", "cscg_sgd") and r["config"]["task"] == "empty_room"
                 and r["config"].get("dataset_id") and r["config"]["init_tau"] == 2.5
                 and r["config"]["n_steps"] == 2000 and not r["config"].get("parent_run_id")]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"runs": runs, "baselines": baselines}, indent=1) + "\n")
    for coords in ("softmax", "square"):
        for eps in sorted({r["adam_eps"] for r in runs + baselines if r["coordinates"] == coords}):
            rs = [r for r in runs + baselines if r["coordinates"] == coords and r["adam_eps"] == eps]
            mean = lambda k: sum(r[k] for r in rs) / len(rs)
            print(f"{coords:8s} eps={eps:<6g} n={len(rs):2d} successors {mean('successor_accuracy'):.4f} "
                  f"test NLL {mean('test_nll_bps'):.4g} navigation {mean('navigation_success'):.3f} "
                  f"active {mean('active_states'):.0f}")


if __name__ == "__main__":
    main()
