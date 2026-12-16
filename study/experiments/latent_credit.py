"""Latent credit on the small room: the softmax's deficit against the fraction of labeled training steps (Section 4, Appendix C)"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
import numpy as np
from small_room import ROOT, SEEDS, configure_cpu, fit, pool, score

METHODS = ["sqrt-adam", "softmax-adam", "sqrt-gd", "softmax-gd"]
FRACTIONS = [0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]


def selected_rates(path):
    return json.loads(Path(path).read_text())["selected_lr"]


def job(method, lr, seed, fraction):
    T, fit_s, problem, _, _ = fit(method, lr, seed, label_fraction=fraction)
    base = {"method": method, "lr": lr, "seed": seed, "label_fraction": fraction,
            "labeled_steps": problem["labeled_steps"]}
    if not np.isfinite(T).all():
        return base | {"finite": False}
    return base | {"finite": True, **score(T, problem), "fit_s": fit_s}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--gpus", type=int, default=0, help="share this many GPUs among the workers (JAX_PLATFORMS=cuda)")
    ap.add_argument("--rates", type=Path, default=ROOT / "data" / "small_room.json",
                    help="small_room.py's results, for the selected rates")
    ap.add_argument("--output", type=Path, default=ROOT / "data" / "latent_credit.json")
    args = ap.parse_args()
    configure_cpu()
    rates = selected_rates(args.rates)
    jobs = [(m, rates[m], s, f) for f in FRACTIONS for m in METHODS for s in SEEDS]
    with pool(args.workers, gpus=args.gpus) as executor:
        runs = list(executor.map(job, *zip(*jobs)))
    for fraction in FRACTIONS:
        line = f"labels {fraction:<6g}"
        for method in METHODS:
            rs = [r for r in runs if r["method"] == method and r["label_fraction"] == fraction and r["finite"]]
            line += f"  {method} {np.mean([r['successor_accuracy'] for r in rs]):.3f} ({len(rs)})"
        print(line, flush=True)
    out = {"methods": METHODS, "selected_lr": {m: rates[m] for m in METHODS},
           "label_fractions": FRACTIONS, "precision": "float64", "runs": runs}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
