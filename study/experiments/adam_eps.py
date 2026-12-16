"""Measure the effect of Adam epsilon on small-room fits."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
import numpy as np
from small_room import GRIDS, ROOT, SEEDS, configure_cpu, fit, pool, score, select

EPSILONS = {"softmax-adam": [1e-8, 1e-12, 1e-16, 1e-20, 1e-40, 1e-100, 1e-300],
            "sqrt-adam": [1e-8, 1e-12, 1e-16, 1e-20, 1e-300]}
METHODS = list(EPSILONS)
STATS_EVERY = 50


def job(method, lr, seed, eps):
    T, fit_s, problem, _, stats = fit(method, lr, seed, eps=eps, stats_every=STATS_EVERY)
    base = {"method": method, "lr": lr, "seed": seed, "eps": eps}
    if not np.isfinite(T).all():
        return base | {"finite": False}
    return base | {"finite": True, **score(T, problem), "fit_s": fit_s,
                   "gradient_scale": {str(k): v for k, v in stats.items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--gpus", type=int, default=0, help="share this many GPUs among the workers (JAX_PLATFORMS=cuda)")
    ap.add_argument("--output", type=Path, default=ROOT / "data" / "adam_eps.json")
    args = ap.parse_args()
    configure_cpu()
    jobs = [(m, lr, s, e) for m in METHODS for e in EPSILONS[m] for lr in GRIDS[m] for s in SEEDS]
    with pool(args.workers, gpus=args.gpus) as executor:
        runs = list(executor.map(job, *zip(*jobs)))
    selected = {m: {} for m in METHODS}
    for method in METHODS:
        for eps in EPSILONS[method]:
            chosen = select([r for r in runs if r["method"] == method and r["eps"] == eps], {method: GRIDS[method]})
            selected[method][str(eps)] = chosen[method]
            best = [r for r in runs if r["method"] == method and r["eps"] == eps and r["lr"] == chosen[method]]
            print(f"eps={eps:<6g} {method:13s} lr={chosen[method]:<6g} test {np.mean([r['test_bps'] for r in best]):.4f} "
                  f"successors {np.mean([r['successor_accuracy'] for r in best]):.4f} "
                  f"active {np.mean([r['active_clones'] for r in best]):.0f} finite {len(best)}/{len(SEEDS)}", flush=True)
    out = {"epsilons": EPSILONS, "methods": METHODS, "grids": {m: GRIDS[m] for m in METHODS},
           "selected_lr": selected, "stats_every": STATS_EVERY, "precision": "float64",
           "selection": "per method and epsilon, the learning rate with the lowest mean validation NLL over the five seeds",
           "runs": runs}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
