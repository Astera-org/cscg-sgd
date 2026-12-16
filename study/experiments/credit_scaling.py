"""Measure posterior transition credit as a function of transition probability."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
import numpy as np
from small_room import N_OBS, ROOT, SEEDS, configure_cpu, fit, pool

METHODS = ["sqrt-adam", "softmax-adam"]
CHECKPOINTS = [0, 10, 100, 2000]
EDGES = np.arange(-30, 1, 1.0)


def expected_counts(T, problem):
    """Exact E-step over the whole training walk: expected use of every transition, given the data."""
    obs, acts, emit = problem["obs"], problem["acts"], problem["emit"]
    onehot = np.eye(N_OBS)[:, emit]
    n, S = len(obs), len(emit)
    alpha, c = np.zeros((n, S)), np.ones(n)
    alpha[0] = onehot[obs[0]] / onehot[obs[0]].sum()
    for t in range(n - 1):
        raw = (alpha[t] @ T[acts[t]]) * onehot[obs[t + 1]]
        c[t + 1] = raw.sum()
        alpha[t + 1] = raw / c[t + 1]
    W = np.zeros((n, S))
    beta = np.ones(S)
    for t in range(n - 2, -1, -1):
        W[t + 1] = onehot[obs[t + 1]] * beta / c[t + 1]
        beta = T[acts[t]] @ W[t + 1]
    xi = np.zeros_like(T)
    for a in range(T.shape[0]):
        m = np.flatnonzero(acts[:-1] == a)
        xi[a] = T[a] * (alpha[m].T @ W[m + 1])
    assert abs(xi.sum() - (n - 1)) < 1e-6 * n, xi.sum()
    return xi


def binned(p, xi, min_count=100):
    """Per decade of p: count, percentiles of log10 xi and of log10 (xi / p)."""
    keep = xi > 0
    lp, lx = np.log10(p[keep]), np.log10(xi[keep])
    lr = lx - lp
    index = np.clip(np.digitize(lp, EDGES) - 1, 0, len(EDGES) - 2)
    rows = []
    for b in range(len(EDGES) - 1):
        sel = index == b
        if not sel.any():
            continue
        rows.append({"log10_p_center": float(EDGES[b] + 0.5), "count": int(sel.sum()),
                     "log10_xi": [float(v) for v in np.percentile(lx[sel], [10, 50, 90])],
                     "log10_r": [float(v) for v in np.percentile(lr[sel], [10, 50, 90])]})
    usable = [r for r in rows if r["count"] >= min_count and r["log10_p_center"] <= -2]
    slope = None
    if len(usable) >= 3:
        x = np.array([r["log10_p_center"] for r in usable])
        y = np.array([r["log10_xi"][1] for r in usable])
        slope = float(np.polyfit(x, y, 1)[0])
    return {"bins": rows, "zero_credit_entries": int((~keep).sum()), "entries": int(len(p)), "slope": slope}


def job(method, lr, seed):
    T, fit_s, problem, snapshots, _ = fit(method, lr, seed, checkpoints=CHECKPOINTS)
    sup = np.asarray(problem["sup"])
    out = {"method": method, "lr": lr, "seed": seed, "finite": bool(np.isfinite(T).all()), "fit_s": fit_s, "checkpoints": {}}
    if not out["finite"]:
        return out
    winners = np.zeros_like(sup)
    rows = np.argwhere(sup.any(-1))
    winners[rows[:, 0], rows[:, 1], T[rows[:, 0], rows[:, 1]].argmax(-1)] = True
    for c in CHECKPOINTS:
        Tc = snapshots[c]
        if not np.isfinite(Tc).all():
            continue
        xi = expected_counts(Tc, problem)
        out["checkpoints"][str(c)] = {"all": binned(Tc[sup], xi[sup]),
                                      "final_argmax": binned(Tc[winners], xi[winners], min_count=20)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--gpus", type=int, default=0, help="share this many GPUs among the workers (JAX_PLATFORMS=cuda)")
    ap.add_argument("--rates", type=Path, default=ROOT / "data" / "small_room.json",
                    help="small_room.py's results, for the selected rates")
    ap.add_argument("--output", type=Path, default=ROOT / "data" / "credit_scaling.json")
    args = ap.parse_args()
    configure_cpu()
    rates = json.loads(args.rates.read_text())["selected_lr"]
    jobs = [(m, rates[m], s) for m in METHODS for s in SEEDS]
    with pool(args.workers, gpus=args.gpus) as executor:
        runs = list(executor.map(job, *zip(*jobs)))
    for method in METHODS:
        for c in CHECKPOINTS:
            for subset in ("all", "final_argmax"):
                slopes = [r["checkpoints"][str(c)][subset]["slope"] for r in runs if r["method"] == method and str(c) in r["checkpoints"]]
                slopes = [s for s in slopes if s is not None]
                print(f"{method:13s} after {c:5d} updates, {subset:12s}: slope of log credit vs log probability "
                      f"{np.mean(slopes) if slopes else float('nan'):.2f} (per walk {' '.join(f'{s:.2f}' for s in slopes)})", flush=True)
    out = {"methods": METHODS, "selected_lr": {m: rates[m] for m in METHODS},
           "checkpoints": CHECKPOINTS, "bin_edges_log10_p": EDGES.tolist(), "precision": "float64", "runs": runs}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
