"""Learning curves and argmax commitment on the small room: where does the softmax's mass stay?"""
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
CHECKPOINTS = [0, 1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 300, 500, 700, 1000, 1500, 2000]


def selected_rates(path):
    return json.loads(Path(path).read_text())["selected_lr"]


def job(method, lr, seed):
    T, fit_s, problem, snapshots, _ = fit(method, lr, seed, checkpoints=CHECKPOINTS)
    base = {"method": method, "lr": lr, "seed": seed}
    if not np.isfinite(T).all():
        return base | {"finite": False}
    rows = np.asarray(problem["sup"]).any(-1)
    final = score(T, problem, with_labels=True)
    active_rows = rows & final["_used"][None, :]
    initial_argmax, final_argmax = snapshots[0].argmax(-1), T.argmax(-1)
    curve = []
    for c in CHECKPOINTS:
        Tc = snapshots[c]
        argmax = Tc.argmax(-1)
        curve.append({"update": c, **score(Tc, problem),
                      "argmax_equals_initial": float((argmax == initial_argmax)[active_rows].mean()),
                      "argmax_equals_final": float((argmax == final_argmax)[active_rows].mean()),
                      "argmax_equals_initial_all_rows": float((argmax == initial_argmax)[rows].mean()),
                      "mass_on_initial_argmax": float(np.take_along_axis(Tc, initial_argmax[..., None], -1)[active_rows].mean())})
    still = (final_argmax == initial_argmax)[active_rows]
    wrong = ~final["_row_correct"][active_rows]
    return base | {"finite": True, "fit_s": fit_s, "active_rows": int(active_rows.sum()), "supported_rows": int(rows.sum()),
                   "curve": curve,
                   "overlap": {"rows_at_initial_argmax": int(still.sum()), "wrong_rows": int(wrong.sum()),
                               "both": int((still & wrong).sum()),
                               "wrong_given_at_initial": float(wrong[still].mean()) if still.any() else None,
                               "at_initial_given_wrong": float(still[wrong].mean()) if wrong.any() else None}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--gpus", type=int, default=0, help="share this many GPUs among the workers (JAX_PLATFORMS=cuda)")
    ap.add_argument("--rates", type=Path, default=ROOT / "data" / "small_room.json",
                    help="small_room.py's results, for the selected rates")
    ap.add_argument("--output", type=Path, default=ROOT / "data" / "commitment.json")
    args = ap.parse_args()
    configure_cpu()
    rates = selected_rates(args.rates)
    jobs = [(m, rates[m], s) for m in METHODS for s in SEEDS]
    with pool(args.workers, gpus=args.gpus) as executor:
        runs = list(executor.map(job, *zip(*jobs)))
    for method in METHODS:
        rs = [r for r in runs if r["method"] == method and r["finite"]]
        last = [r["curve"][-1] for r in rs]
        print(f"{method:13s} lr={rates[method]:<6g} successors {np.mean([c['successor_accuracy'] for c in last]):.4f} "
              f"argmax still initial {np.mean([c['argmax_equals_initial'] for c in last]):.3f} "
              f"wrong|at-initial {np.mean([r['overlap']['wrong_given_at_initial'] or 0 for r in rs]):.3f} "
              f"at-initial|wrong {np.mean([r['overlap']['at_initial_given_wrong'] or 0 for r in rs]):.3f} "
              f"finite {len(rs)}/{len(SEEDS)}", flush=True)
    out = {"methods": METHODS, "selected_lr": {m: rates[m] for m in METHODS},
           "checkpoints": CHECKPOINTS, "precision": "float64", "runs": runs}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
