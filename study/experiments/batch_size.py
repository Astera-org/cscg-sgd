"""Minibatch size on the small room: does gradient noise stall the softmax under Adam?"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
import numpy as np
from small_room import GRIDS, ROOT, SEEDS, configure_cpu, fit, pool, score, select

BATCHES = [256, 1024]
METHODS = ["softmax-adam", "sqrt-adam"]
STATS_EVERY = 500


def job(method, lr, seed, batch, eps):
    T, fit_s, problem, _, stats = fit(method, lr, seed, batch=batch, eps=eps, stats_every=STATS_EVERY)
    base = {"method": method, "lr": lr, "seed": seed, "batch": batch, "eps": eps}
    if not np.isfinite(T).all():
        return base | {"finite": False}
    return base | {"finite": True, **score(T, problem), "fit_s": fit_s,
                   "gradient_scale": {str(k): v for k, v in stats.items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--gpus", type=int, default=0, help="share this many GPUs among the workers (JAX_PLATFORMS=cuda)")
    ap.add_argument("--batches", type=int, nargs="+", default=BATCHES)
    ap.add_argument("--eps", type=float, default=1e-8, help="Adam's epsilon")
    ap.add_argument("--output", type=Path, default=ROOT / "data" / "batch_size.json")
    args = ap.parse_args()
    configure_cpu()
    jobs = [(m, lr, s, b, args.eps) for b in args.batches for m in METHODS for lr in GRIDS[m] for s in SEEDS]
    with pool(args.workers, gpus=args.gpus) as executor:
        runs = list(executor.map(job, *zip(*jobs)))
    selected = {}
    for batch in args.batches:
        chosen = select([r for r in runs if r["batch"] == batch], {m: GRIDS[m] for m in METHODS})
        selected[str(batch)] = chosen
        for method in METHODS:
            best = [r for r in runs if r["method"] == method and r["batch"] == batch and r["lr"] == chosen[method]]
            print(f"batch={batch:<5d} {method:13s} lr={chosen[method]:<6g} test {np.mean([r['test_bps'] for r in best]):.4f} "
                  f"successors {np.mean([r['successor_accuracy'] for r in best]):.4f} "
                  f"active {np.mean([r['active_clones'] for r in best]):.0f} finite {len(best)}/{len(SEEDS)} "
                  f"fit_s {np.median([r['fit_s'] for r in best]):.0f}", flush=True)
    out = {"batches": args.batches, "eps": args.eps, "methods": METHODS, "grids": {m: GRIDS[m] for m in METHODS},
           "selected_lr": selected, "stats_every": STATS_EVERY, "precision": "float64",
           "platform": os.environ.get("JAX_PLATFORMS", "cpu"),
           "selection": "per batch size, the learning rate with the lowest mean validation NLL over the five seeds",
           "runs": runs}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
