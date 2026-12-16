"""Time a CPU fit and its consolidation phase on the first independent empty-room training walk."""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOY = ROOT.parent / "cscg-sgd" / "experiments" / "toy"
ROOM_RUNS = ROOT.parent / "cscg-sgd" / "data" / "toy" / "runs.json"
WALK, TRAIN_SEED = "empty_room-d1", 1042
METRICS = ["validation_nll_bps", "test_nll_bps", "successor_accuracy", "edge_f1", "navigation_success", "active_states"]


def machine():
    """Chip, cores and memory (macOS), else what the platform module knows."""
    try:
        out = subprocess.run(["system_profiler", "SPHardwareDataType"], capture_output=True, text=True,
                             check=True).stdout
        fields = dict(line.strip().split(": ", 1) for line in out.splitlines() if ": " in line)
        return {"chip": fields["Chip"], "cores": fields["Total Number of Cores"], "memory": fields["Memory"]}
    except (OSError, subprocess.CalledProcessError, KeyError):
        return {"chip": platform.processor() or platform.machine(), "cores": str(os.cpu_count())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT / "results" / "cpu_time")
    ap.add_argument("--output", type=Path, default=ROOT / "data" / "cpu_time.json")
    args = ap.parse_args()
    root = args.root.resolve()
    gpu = [r for r in json.loads(ROOM_RUNS.read_text())["runs"]
           if r["config"].get("dataset_id") == WALK and r["config"]["method"] == "cscg_sgd"
           and r["config"]["init_tau"] == 2.5]
    gpu.sort(key=lambda r: "parent_run_id" in r["config"])
    assert len(gpu) == 2 and gpu[1]["config"]["parent_run_id"] == gpu[0]["run_id"]
    root.mkdir(parents=True, exist_ok=True)
    (root / "queue.json").write_text(json.dumps({"runs": [r["config"] for r in gpu]}, indent=1))
    env = os.environ | {"JAX_PLATFORMS": "cpu"}
    if not (root / "datasets" / WALK / "dataset.json").exists():
        subprocess.run([sys.executable, "dataset.py", "--task", "empty_room", "--output", str(root / "datasets" / WALK),
                        "--train-seed", str(TRAIN_SEED)], cwd=TOY, env=env, check=True)
    for index, r in enumerate(gpu):
        if not (root / "runs" / r["run_id"] / "run.json").exists():
            subprocess.run([sys.executable, "-u", "run.py", "--queue", str(root / "queue.json"), "--index", str(index),
                            "--root", str(root)], cwd=TOY, env=env, check=True)

    import jax
    runs = []
    for r, phase in zip(gpu, ("fit", "consolidation")):
        folder = root / "runs" / r["run_id"]
        cpu_run = json.loads((folder / "run.json").read_text())
        cpu_training = json.loads((folder / "training.json").read_text())
        runs.append({"run_id": r["run_id"], "phase": phase, "config": r["config"],
                     "cpu": {"fit_wall_s": cpu_training["fit_wall_s"], "training_s": cpu_training["training_s"]}
                            | {k: cpu_run["metrics"][k] for k in METRICS},
                     "gpu": {"fit_wall_s": r["training"]["fit_wall_s"], "training_s": r["training"]["training_s"]}
                            | {k: r["metrics"][k] for k in METRICS}})
    out = {"machine": machine(), "jax": jax.__version__, "walk": WALK, "runs": runs,
           "cpu_fit_wall_s": sum(r["cpu"]["fit_wall_s"] for r in runs),
           "gpu_fit_wall_s": sum(r["gpu"]["fit_wall_s"] for r in runs),
           "note": "fit_wall_s: wall time of a whole fit (compilation and periodic validation included), as in Table 2;"
                   " gpu: the reported run on one GPU"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1) + "\n")
    for r in runs:
        print(f"{r['phase']:13s} CPU {r['cpu']['fit_wall_s']:7.1f} s  GPU {r['gpu']['fit_wall_s']:5.1f} s  "
              f"recovered {r['cpu']['successor_accuracy']:.3f}/{r['gpu']['successor_accuracy']:.3f}  "
              f"test NLL {r['cpu']['test_nll_bps']:.3g}/{r['gpu']['test_nll_bps']:.3g}  "
              f"active {r['cpu']['active_states']}/{r['gpu']['active_states']}")
    print(f"total CPU {out['cpu_fit_wall_s'] / 60:.1f} min, GPU {out['gpu_fit_wall_s'] / 60:.2f} min -> {args.output}")


if __name__ == "__main__":
    main()
