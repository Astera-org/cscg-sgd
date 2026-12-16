"""Peak GPU memory and time per iteration of cscg_tau EM for one backward kernel (fresh process)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import numpy as np
from algorithms.cscg import cscg_tau


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--clones", type=int, required=True)
    p.add_argument("--mode", required=True)
    p.add_argument("--segment", type=int, default=0, help="EM segment length; 0 = one segment per episode")
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    d = np.load(f"{a.data}/train.npz")
    obs, act = d["observations"].ravel(), d["actions"].ravel()
    n_obs = int(obs.max()) + 1
    splits = len(obs) // a.segment if a.segment else len(d["lengths"])
    times = []
    cfg = cscg_tau.CscgEmConfig(n_clones=np.full(n_obs, a.clones, np.int32), tau_init=2.5, tau_train=1e-6,
                                sparse_transition_support=True, num_splits=splits, seed=0, term_early=False,
                                verbose_every=1, n_iter=a.iters, em_backward_mode=a.mode)
    t0 = time.perf_counter()
    cscg_tau.cscg_em(obs, act, cfg, n_observations=n_obs, n_actions=3,
                     progress_callback=lambda row: times.append(float(row.iteration_elapsed_s)))
    peaks = [(d.memory_stats() or {}).get("peak_bytes_in_use") for d in jax.devices() if d.platform == "gpu"]
    peaks = [p for p in peaks if p is not None]
    record = dict(data=Path(a.data).name, clones=a.clones, states=a.clones * n_obs, mode=a.mode, splits=splits, iters=a.iters,
                  wall_s=time.perf_counter() - t0, iteration_s_median=float(np.median(times[1:] or times)),
                  peak_gb=max(peaks) / 1e9 if peaks else None)
    print(record, flush=True)
    with open(a.out, "w") as f:
        json.dump(record, f, indent=1)


if __name__ == "__main__":
    main()
