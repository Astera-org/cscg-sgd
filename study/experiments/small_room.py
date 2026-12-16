"""Parameterization x optimizer on a small aliased room (Section 4, Table 1)."""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GRID = np.array([[1, 5, 5, 5, 2],
                 [7, 0, 0, 0, 8],
                 [7, 0, 0, 0, 8],
                 [3, 6, 6, 6, 4]])
H, W = GRID.shape
DELTA = [(-1, 0), (0, 1), (1, 0), (0, -1)]
N_TRUE = H * W * 4
N_OBS = int(GRID.max()) + 1
CLONES, STEPS, BATCH, CHUNK, TAU = 32, 2000, 64, 32, 2.5
RADIUS = 2.0
GRIDS = {"sqrt-adam": [0.02, 0.06, 0.2, 0.6, 2.0, 6.0, 20.0], "softmax-adam": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0],
         "projected-adam": [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0],
         "sqrt-gd": [40, 120, 400, 1200, 4000, 12000], "softmax-gd": [30, 100, 300, 1000, 3000, 10000],
         "projected-gd": [0.1, 0.3, 1, 3, 10, 30], "eg": [1, 3, 10, 30, 100, 300, 1000]}
SEEDS = range(5)
ADAM_BETAS = (0.9, 0.999)


def _step(r, c, d, a):
    if a == 1:
        return r, c, (d - 1) % 4
    if a == 2:
        return r, c, (d + 1) % 4
    nr, nc = r + DELTA[d][0], c + DELTA[d][1]
    return (nr, nc, d) if 0 <= nr < H and 0 <= nc < W else (r, c, d)


SUCC = np.zeros((N_TRUE, 3), int)
for _s in range(N_TRUE):
    _cell, _d = divmod(_s, 4)
    for _a in range(3):
        _nr, _nc, _nd = _step(*divmod(_cell, W), _d, _a)
        SUCC[_s, _a] = (_nr * W + _nc) * 4 + _nd
EMIT = np.repeat(GRID.reshape(-1), 4)

DESIGNATED = np.zeros(N_TRUE, int)
for _m in range(N_OBS):
    _poses = np.flatnonzero(EMIT == _m)
    assert len(_poses) <= CLONES
    DESIGNATED[_poses] = CLONES * _m + np.arange(len(_poses))


def walk(n, seed):
    rng = np.random.default_rng(seed)
    acts = rng.integers(0, 3, n)
    s = int(rng.integers(0, N_TRUE))
    states = np.empty(n, int)
    for t in range(n):
        states[t] = s
        s = SUCC[s, acts[t]]
    return EMIT[states], acts, states


def floor_bits(split):
    """NLL of the true model on 200-step segments started uniformly over poses with the first symbol."""
    obs, acts, _ = split
    total, m = 0.0, (len(acts) - 1) // 200
    for i in range(m):
        alpha = (EMIT == obs[i * 200]).astype(float)
        alpha /= alpha.sum()
        for t in range(i * 200, (i + 1) * 200):
            nxt = np.zeros(N_TRUE)
            np.add.at(nxt, SUCC[:, acts[t]], alpha)
            nxt *= EMIT == obs[t + 1]
            total -= np.log2(nxt.sum())
            alpha = nxt / nxt.sum()
    return total / (m * 200)


def prepare(seed, label_fraction=0.0, batch=BATCH):
    """Shared data, initialization, minibatches and likelihood for fitting and diagnostics."""
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    obs, acts, states = walk(20000, seed)
    emit = np.repeat(np.arange(N_OBS), CLONES)
    seen = np.zeros((3, N_OBS, N_OBS), bool)
    seen[acts[:-1], obs[:-1], obs[1:]] = True
    sup = jnp.asarray(seen[:, emit][:, :, emit])
    pose_rows = np.zeros((N_TRUE, len(emit)))
    pose_rows[np.arange(N_TRUE), DESIGNATED] = 1.0
    evidence = jnp.asarray(np.concatenate([np.eye(N_OBS)[:, emit], pose_rows]))
    ev = obs.copy()
    if label_fraction > 0:
        labeled = np.random.default_rng(seed + 2000).random(len(obs)) < label_fraction
        ev[labeled] = N_OBS + states[labeled]

    def nll(T, e, a):
        alpha = evidence[e[:, 0]]
        alpha = alpha / alpha.sum(1, keepdims=True)

        def body(alpha, x):
            act, nxt = x
            raw = jnp.einsum("bi,kij->kbj", alpha, T)[act, jnp.arange(alpha.shape[0])] * evidence[nxt]
            p = jnp.maximum(raw.sum(1), 1e-300)
            return raw / p[:, None], -jnp.log(p)
        _, nats = jax.lax.scan(body, alpha, (a.T, e[:, 1:].T))
        return nats.mean() / np.log(2)

    key = jax.random.PRNGKey(seed)
    g0 = jax.random.gamma(key, TAU / jnp.maximum(sup.sum(-1, keepdims=True), 1), sup.shape)
    P0 = jnp.where(sup, jnp.maximum(g0, 1e-30), 0.0)
    P0 = P0 / P0.sum(-1, keepdims=True)
    starts = np.random.default_rng(seed + 1000).integers(0, len(acts) - CHUNK - 1, (STEPS, batch))
    return {"obs": obs, "acts": acts, "ev": ev, "emit": emit, "sup": sup, "onehot": evidence[:N_OBS], "P0": P0,
            "starts": starts, "nll": nll, "label_fraction": label_fraction, "labeled_steps": int((ev >= N_OBS).sum()),
            "batch": batch}


def prepare_problem(seed):
    """Table 1's problem as a tuple (eg_diagnostic.py)."""
    p = prepare(seed)
    return p["obs"], p["acts"], p["emit"], p["sup"], p["onehot"], p["P0"], p["starts"], p["nll"]


def eg_update(theta, gradient, support, rate):
    """Exponentiated gradient in log coordinates, with the experiment's support mask."""
    import jax
    import jax.numpy as jnp
    z = jnp.where(support, theta - rate * gradient, -1e30)
    z = z - jax.nn.logsumexp(z, axis=-1, keepdims=True)
    return jnp.where(support, z, 0.0)


def fit(method, lr, seed, *, eps=1e-8, label_fraction=0.0, batch=BATCH, checkpoints=(), stats_every=0):
    """One fit of ``method`` at rate ``lr`` on walk ``seed``."""
    import jax
    import jax.numpy as jnp
    import optax
    param, opt_name = (method, "gd") if method == "eg" else method.rsplit("-", 1)
    problem = prepare(seed, label_fraction, batch)
    sup, P0, starts, nll = problem["sup"], problem["P0"], problem["starts"], problem["nll"]
    if param == "sqrt":
        theta = RADIUS * jnp.sqrt(P0)
        def to_T(th):
            sq = jnp.where(sup, th ** 2, 0.0)
            return sq / jnp.maximum(sq.sum(-1, keepdims=True), 1e-30)
    elif param in ("softmax", "eg"):
        theta = jnp.where(sup, jnp.log(P0 + 1e-30), 0.0)
        def to_T(th):
            return jax.nn.softmax(jnp.where(sup, th, -1e30), axis=-1) * sup
    else:
        theta = P0
        def to_T(th):
            return th

    def project(v):
        big = jnp.where(sup, v, -1e9)
        srt = -jnp.sort(-big, axis=-1)
        css = jnp.cumsum(jnp.where(srt > -1e8, srt, 0.0), axis=-1)
        k = jnp.arange(1, v.shape[-1] + 1)
        rho = jnp.max(jnp.where((srt - (css - 1) / k > 0) & (srt > -1e8), k, 0), axis=-1, keepdims=True)
        tau = (jnp.take_along_axis(css, rho - 1, axis=-1) - 1) / rho
        return jnp.where(sup, jnp.maximum(v - tau, 0.0), 0.0)

    schedule = optax.cosine_decay_schedule(lr, STEPS)
    opt = optax.adam(schedule, b1=ADAM_BETAS[0], b2=ADAM_BETAS[1], eps=eps) if opt_name == "adam" else optax.sgd(schedule)
    state = opt.init(theta)
    ev_j, acts_j = jnp.asarray(problem["ev"]), jnp.asarray(problem["acts"])

    @jax.jit
    def update(theta, state, start, i):
        idx = start[:, None] + jnp.arange(CHUNK + 1)[None]
        if param == "eg":
            g = jax.grad(lambda T: nll(T, ev_j[idx], acts_j[idx[:, :-1]]))(to_T(theta))
            return eg_update(theta, g, sup, schedule(i)), state
        g = jax.grad(lambda th: nll(to_T(th), ev_j[idx], acts_j[idx[:, :-1]]))(theta)
        upd, state = opt.update(g, state, theta)
        new = optax.apply_updates(theta, upd)
        if param == "projected":
            new = project(new)
        if param == "sqrt":
            norm = jnp.sqrt(jnp.where(sup, new ** 2, 0.0).sum(-1, keepdims=True))
            new = RADIUS * jnp.where(sup, new / jnp.maximum(norm, 1e-30), 0.0)
        return new, state

    @jax.jit
    def gradient_scale(state):
        adam = state[0]
        nu_hat = adam.nu / (1 - ADAM_BETAS[1] ** adam.count)
        return jnp.sqrt(nu_hat)[sup]

    def scale_stats(state):
        scale = np.asarray(gradient_scale(state))
        return {"log10_deciles": np.log10(np.quantile(scale, np.linspace(0.1, 0.9, 9))).tolist(),
                "fraction_below_eps": float(np.mean(scale < eps))}

    snapshots, stats = {}, {}
    if 0 in checkpoints:
        snapshots[0] = np.asarray(to_T(theta), dtype=np.float64)
    t0 = time.time()
    for i in range(STEPS):
        theta, state = update(theta, state, jnp.asarray(starts[i]), i)
        if (i + 1) in checkpoints:
            snapshots[i + 1] = np.asarray(to_T(theta), dtype=np.float64)
        if stats_every and opt_name == "adam" and (i + 1) % stats_every == 0:
            stats[i + 1] = scale_stats(state)
    T = np.asarray(to_T(theta), dtype=np.float64)
    fit_s = time.time() - t0
    return T, fit_s, problem, snapshots, stats


def score(T, problem, with_labels=False):
    """Validation and test NLL (bits per observation), recovered transitions and active clones of a table."""
    import jax.numpy as jnp
    nll, emit = problem["nll"], problem["emit"]

    def segments(split):
        o, a, _ = split
        m = (len(a) - 1) // 200
        obs = np.stack([o[i * 200:(i + 1) * 200 + 1] for i in range(m)])
        acts = np.stack([a[i * 200:(i + 1) * 200] for i in range(m)])
        return float(nll(jnp.asarray(T), jnp.asarray(obs), jnp.asarray(acts)))

    validation, test = walk(4000, 500), walk(4000, 999)
    o, a, s = test
    on = np.eye(N_OBS)[:, emit]
    counts = np.zeros((len(emit), N_TRUE))
    alpha = on[o[0]] / on[o[0]].sum()
    for t in range(len(a) - 1):
        counts[:, s[t]] += alpha
        alpha = (alpha @ T[a[t]]) * on[o[t + 1]]
        alpha = alpha / alpha.sum() if alpha.sum() > 0 else on[o[t + 1]] / on[o[t + 1]].sum()
    label, used = counts.argmax(1), counts.sum(1) > 1
    correct = [label[T[act, c].argmax()] == SUCC[label[c], act] for c in np.where(used)[0] for act in range(3)]
    result = {"validation_bps": segments(validation), "test_bps": segments(test),
              "successor_accuracy": float(np.mean(correct)), "active_clones": int(used.sum())}
    if with_labels:
        row_correct = np.zeros(T.shape[:2], bool)
        for act in range(3):
            row_correct[act] = label[T[act].argmax(-1)] == SUCC[label, act]
        result["_label"], result["_used"], result["_row_correct"] = label, used, row_correct
    return result


def fit_and_score(method, lr, seed):
    T, fit_s, problem, _, _ = fit(method, lr, seed)
    if not np.isfinite(T).all():
        return {"method": method, "lr": lr, "seed": seed, "finite": False}
    return {"method": method, "lr": lr, "seed": seed, "finite": True, **score(T, problem), "fit_s": fit_s}


def select(runs, grids, seeds=SEEDS):
    """Each method's rate: the lowest mean validation NLL over the seeds, among rates where every run is finite."""
    selected = {}
    for method, grid in grids.items():
        def mean_validation(lr):
            vals = [r["validation_bps"] for r in runs if r["method"] == method and r["lr"] == lr and r["finite"]]
            return np.mean(vals) if len(vals) == len(seeds) else np.inf
        selected[method] = min(grid, key=mean_validation)
    return selected


def configure_cpu():
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")


def _pin(counter, cores, gpus):
    with counter.get_lock():
        index = counter.value
        counter.value += 1
    if gpus:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(index % gpus)
        os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        return
    if cores and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {cores[index % len(cores)]})


def pool(workers, gpus=0):
    """A process pool whose workers are each pinned to one CPU (Linux): JAX's CPU runtime starts a thread per hardware thread in every process, and on a shared machine the idle pools of many workers oversubscribe it."""
    import multiprocessing
    cores = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    return ProcessPoolExecutor(workers, initializer=_pin, initargs=(multiprocessing.Value("i", 0), cores, gpus))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--gpus", type=int, default=0, help="share this many GPUs among the workers (JAX_PLATFORMS=cuda)")
    ap.add_argument("--output", type=Path, default=ROOT / "data" / "small_room.json")
    args = ap.parse_args()
    configure_cpu()
    jobs = [(m, lr, s) for m, grid in GRIDS.items() for lr in grid for s in SEEDS]
    with pool(args.workers, gpus=args.gpus) as executor:
        runs = list(executor.map(fit_and_score, *zip(*jobs)))
    selected = select(runs, GRIDS)
    for method, grid in GRIDS.items():
        best = [r for r in runs if r["method"] == method and r["lr"] == selected[method]]
        print(f"{method:15s} lr={selected[method]:<7} test {np.mean([r['test_bps'] for r in best]):.4f} "
              f"successors {np.mean([r['successor_accuracy'] for r in best]):.3f} "
              f"active {np.mean([r['active_clones'] for r in best]):.0f}  "
              f"(edge of grid: {selected[method] in (grid[0], grid[-1])})", flush=True)
    out = {"room": GRID.tolist(), "clones_per_symbol": CLONES, "updates": STEPS,
           "batch": BATCH, "chunk": CHUNK, "init_concentration": TAU, "grids": GRIDS, "selected_lr": selected,
           "floor_bps": {"validation": floor_bits(walk(4000, 500)), "test": floor_bits(walk(4000, 999))},
           "precision": "float64",
           "selection": "learning rate with the lowest mean validation NLL over the five seeds", "runs": runs}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1) + "\n")
    print("floor", out["floor_bps"])


if __name__ == "__main__":
    main()
