"""Common likelihood, graph and navigation evaluation for all toy learners."""
from __future__ import annotations

from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from common import write_json
from jax.scipy.special import logsumexp
from scipy.special import logsumexp as numpy_logsumexp


@partial(jax.jit, static_argnames=("clones", "beliefs"))
def _forward_log(logT, logpi, obs, actions, *, clones, beliefs=False):
    n_states = logT.shape[-1]
    max_c = max(clones)
    offsets = jnp.asarray(np.r_[0, np.cumsum(clones)], dtype=jnp.int32)
    ids = jnp.minimum(offsets[:-1, None] + jnp.arange(max_c)[None, :], n_states - 1)
    valid = jnp.arange(max_c)[None, :] < jnp.asarray(clones)[:, None]
    initial = jnp.where(valid[obs[0]], logpi[ids[obs[0]]], -jnp.inf)
    p0 = logsumexp(initial)
    alpha0 = jnp.where(jnp.isfinite(p0), initial - p0, -jnp.inf)

    def step(alpha, inputs):
        a, old, new = inputs
        block = logT[a][ids[old, :, None], ids[new, None, :]]
        raw = jnp.where(valid[new], logsumexp(alpha[:, None] + block, axis=0), -jnp.inf)
        p = logsumexp(raw)
        updated = jnp.where(jnp.isfinite(p), raw - p, -jnp.inf)
        bits = -p / jnp.log(2.)
        return updated, (bits, updated) if beliefs else bits

    final, values = jax.lax.scan(step, alpha0, (actions[:-1], obs[:-1], obs[1:]))
    if beliefs:
        bits, alphas = values
        return jnp.r_[-p0 / jnp.log(2.), bits], jnp.concatenate([alpha0[None], alphas]), final
    return jnp.r_[-p0 / jnp.log(2.), values], final


def forward(T, pi, obs, actions, *, clones, beliefs=False, log_beliefs=False):
    """Compute evaluation probabilities in float64."""
    with np.errstate(divide="ignore"):
        logT = np.log(np.asarray(T, dtype=np.float64))
        logpi = np.log(np.asarray(pi, dtype=np.float64))
    with jax.enable_x64(True):
        out = _forward_log(jnp.asarray(logT), jnp.asarray(logpi), jnp.asarray(obs),
                           jnp.asarray(actions), clones=clones, beliefs=beliefs)
        # Materialize inside the scoped precision setting, including exp.
        if log_beliefs:
            return tuple(np.asarray(a) for a in out)
        return (np.asarray(out[0]), *(np.asarray(jnp.exp(a)) for a in out[1:]))


def score_split(T, pi, clones, data, return_beliefs=False):
    offset = 0
    bits, probabilities, totals = [], [], []
    for length in data["lengths"]:
        end = offset + int(length)
        out = forward(T, pi, data["observations"][offset:end],
                      data["actions"][offset:end],
                      clones=tuple(int(c) for c in clones), beliefs=return_beliefs)
        b = np.asarray(out[0])
        bits.append(b)
        totals.append(float(np.sum(b, dtype=np.float64)))
        if return_beliefs:
            probabilities.append(np.asarray(out[1]))
        offset = end
    values = np.concatenate(bits)
    result = {"nll_bps": float(np.mean(values, dtype=np.float64)),
              "bits": values, "sequence_bits": np.asarray(totals),
              "lengths": np.asarray(data["lengths"])}
    if return_beliefs:
        result["beliefs"] = np.concatenate(probabilities)
    offset = 0
    conditional = []
    for length in data["lengths"]:
        conditional.append(values[offset + min(64, int(length)):offset + int(length)])
        offset += int(length)
    after_burnin = np.concatenate(conditional)
    result["nll_after_64_bps"] = float(np.mean(after_burnin, dtype=np.float64)) if len(after_burnin) else float("nan")
    return result


def numpy_reference(T, pi, clones, obs, actions):
    """Independent dense float64 scorer for short parity fixtures."""
    emission = np.repeat(np.arange(len(clones)), clones)
    alpha = np.asarray(pi, dtype=np.float64) * (emission == obs[0])
    bits = [-np.log2(alpha.sum())]
    alpha /= alpha.sum()
    for a, o in zip(actions[:-1], obs[1:], strict=True):
        alpha = (alpha @ np.asarray(T[a], dtype=np.float64)) * (emission == o)
        p = alpha.sum()
        if p == 0:
            return np.inf
        bits.append(-np.log2(p))
        alpha /= p
    return float(np.mean(bits))


def numpy_log_reference(T, pi, clones, obs, actions):
    """Independent dense NumPy log-domain reference, including impossible paths."""
    emission = np.r_[np.repeat(np.arange(len(clones)), clones),
                     np.full(T.shape[-1] - sum(clones), -1)]
    with np.errstate(divide="ignore"):
        logT, alpha = np.log(np.asarray(T, dtype=np.float64)), np.log(np.asarray(pi, dtype=np.float64))
    alpha[emission != obs[0]] = -np.inf
    total = numpy_logsumexp(alpha)
    if not np.isfinite(total):
        return np.inf
    alpha -= total
    for a, o in zip(actions[:-1], obs[1:], strict=True):
        alpha = numpy_logsumexp(alpha[:, None] + logT[a], axis=0)
        alpha[emission != o] = -np.inf
        p = numpy_logsumexp(alpha)
        if not np.isfinite(p):
            return np.inf
        total += p
        alpha -= p
    return float(-total / len(obs) / np.log(2.))


def graph_metrics(T, clones, calibration, truth, world):
    offsets = np.r_[0, np.cumsum(clones)]
    n_states = T.shape[-1]
    true_states = world["successor"].shape[0]
    counts = np.zeros((true_states, n_states), dtype=np.float64)
    observations = calibration["observations"]
    posterior = calibration["beliefs"]
    for o, count in enumerate(clones):
        mask = observations == o
        np.add.at(counts[:, offsets[o]:offsets[o + 1]], truth[mask], posterior[mask, :count])
    mapping = counts.argmax(axis=0)
    usage = counts.sum(axis=0)
    active = usage / max(usage.sum(), 1) > 1e-6
    # Active clones with an observed calibration assignment contribute edges.
    assignment = np.eye(true_states, dtype=np.float64)[mapping] * active[:, None]
    source = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1e-300)
    graph = np.einsum("si,aij,jt->ast", source, np.asarray(T, dtype=np.float64), assignment, optimize=True)
    target = world["successor"].T
    mass = graph[np.arange(T.shape[0])[:, None], np.arange(true_states)[None, :], target]
    top = graph.argmax(axis=-1)
    top_correct = (top == target) & (graph.max(axis=-1) > 0)
    predicted = graph >= 0.1
    true_edges = np.zeros_like(predicted)
    true_edges[np.arange(T.shape[0])[:, None], np.arange(true_states)[None, :], target] = True
    tp = int((predicted & true_edges).sum())
    fp = int((predicted & ~true_edges).sum())
    fn = int((~predicted & true_edges).sum())
    covered = np.unique(mapping[active])
    metrics = {"successor_probability_mass": float(mass.mean()),
               "successor_accuracy": float(top_correct.mean()),
               "edge_precision": tp / max(tp + fp, 1), "edge_recall": tp / (tp + fn),
               "edge_f1": 2 * tp / max(2 * tp + fp + fn, 1),
               "state_coverage": len(covered) / true_states,
               "active_states": int(active.sum()), "allocated_states": n_states,
               "duplicate_active_clones": int(active.sum()) - len(covered),
               "edge_threshold": 0.1, "activity_threshold": 1e-6}
    artifacts = {"calibration_counts": counts, "clone_to_pose": mapping,
                 "clone_usage": usage, "aligned_transition": graph,
                 "correct_successor_mass": mass, "true_successors": target}
    return metrics, artifacts


def filter_history(T, pi, clones, obs, actions, *, logarithmic=False):
    out = forward(T, pi, obs, actions, clones=tuple(int(c) for c in clones), log_beliefs=True)
    offsets = np.r_[0, np.cumsum(clones)]
    belief = np.full(T.shape[-1], -np.inf, dtype=np.float64)
    belief[offsets[obs[-1]]:offsets[obs[-1] + 1]] = np.asarray(out[-1])[:clones[obs[-1]]]
    return belief if logarithmic else np.exp(belief)


@jax.jit
def goal_values(T, goals):
    def step(_, value):
        expected = jnp.einsum("aij,jg->aig", T, value)
        return jnp.where(goals, 1.0, 0.99 * expected.max(axis=0))
    value = jax.lax.fori_loop(0, 256, step, goals.astype(jnp.float32))
    return jnp.einsum("aij,jg->aig", T, value)


def navigation(T, pi, clones, data, truth, world, max_actions):
    trials = len(data["start_observations"])
    starts, goals, valid_histories = [], [], []
    for i in range(trials):
        starts.append(filter_history(T, pi, clones, data["start_observations"][i], data["start_actions"][i], logarithmic=True))
        goal_belief = filter_history(T, pi, clones, data["goal_observations"][i], data["goal_actions"][i])
        order = np.argsort(-goal_belief, kind="stable")
        count = int(np.searchsorted(np.cumsum(goal_belief[order]), 0.99) + 1)
        goal_set = np.zeros(T.shape[-1], dtype=bool)
        valid = bool(np.isfinite(starts[-1]).any() and goal_belief.sum() > 0)
        if valid:
            goal_set[order[:count]] = True
        valid_histories.append(valid)
        goals.append(goal_set)
    goal_sets = np.stack(goals, axis=1)
    q = np.asarray(goal_values(jnp.asarray(T), jnp.asarray(goal_sets)))
    state_emission = np.r_[np.repeat(np.arange(len(clones)), clones),
                           np.full(T.shape[-1] - int(np.sum(clones)), -1)]
    with np.errstate(divide="ignore"):
        logT = np.log(np.asarray(T, dtype=np.float64))
    results = []
    actions = np.full((trials, max_actions), -1, dtype=np.int32)
    poses = np.full((trials, max_actions + 1), -1, dtype=np.int32)
    observations = np.full_like(poses, -1)
    confidence = np.zeros_like(poses, dtype=np.float32)
    for i in range(trials):
        log_belief = starts[i].copy()
        belief = np.exp(log_belief)
        state, goal = int(truth["start"][i]), int(truth["goal"][i])
        poses[i, 0] = state
        observations[i, 0] = world["emission"][state]
        reached = state == goal
        stopped = False
        n_actions = 0
        impossible = not valid_histories[i]
        for t in range(max_actions + 1):
            if impossible:
                break
            confidence[i, t] = belief[goal_sets[:, i]].sum()
            if confidence[i, t] >= 0.9:
                stopped = True
                break
            if t == max_actions:
                break
            action = int(np.argmax(q[:, :, i] @ belief))
            state = int(world["successor"][state, action])
            obs = int(world["emission"][state])
            source = np.flatnonzero(np.isfinite(log_belief))
            destination = np.flatnonzero(state_emission == obs)
            raw = numpy_logsumexp(log_belief[source, None] + logT[action][np.ix_(source, destination)], axis=0)
            p = numpy_logsumexp(raw)
            n_actions += 1
            actions[i, t] = action
            poses[i, t + 1] = state
            observations[i, t + 1] = obs
            reached |= state == goal
            if not np.isfinite(p):
                impossible = True
                break
            log_belief[:] = -np.inf
            log_belief[destination] = raw - p
            belief = np.exp(log_belief)
        success = bool(stopped and state == goal and not impossible)
        shortest = int(world["shortest_distances"][truth["start"][i], goal])
        results.append({"trial": i, "success": success, "reached": bool(reached),
                        "actions": n_actions, "shortest_actions": shortest,
                        "spl": float(success * shortest / max(shortest, n_actions, 1)),
                        "stopped": stopped, "impossible_observation": impossible})
    metrics = {"navigation_success": float(np.mean([r["success"] for r in results])),
               "navigation_reached": float(np.mean([r["reached"] for r in results])),
               "navigation_spl": float(np.mean([r["spl"] for r in results])),
               "navigation_trials": trials}
    arrays = {"actions": actions, "true_poses": poses, "observations": observations,
              "goal_confidence": confidence, "goal_sets": goal_sets,
              "initial_beliefs": np.exp(np.asarray(starts)), "initial_log_beliefs": np.asarray(starts)}
    return metrics, results, arrays


def evaluate_model(T, pi, clones, dataset, output, *, task):
    dataset, output = Path(dataset), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    test = score_split(T, pi, clones, np.load(dataset / "test.npz"))
    np.savez_compressed(output / "test_scores.npz", **test)
    cal_data = dict(np.load(dataset / "calibration.npz"))
    cal = score_split(T, pi, clones, cal_data, return_beliefs=True)
    np.savez_compressed(output / "calibration_posteriors.npz", beliefs=cal["beliefs"])
    world = dict(np.load(dataset / "world_truth.npz"))
    graph, arrays = graph_metrics(T, clones, cal_data | cal,
                                  np.load(dataset / "calibration_truth.npz")["states"], world)
    np.savez_compressed(output / "graph.npz", **arrays)
    nav, trials, nav_arrays = navigation(T, pi, clones, np.load(dataset / "navigation.npz"),
                                        np.load(dataset / "navigation_truth.npz"), world,
                                        192)
    np.savez_compressed(output / "navigation.npz", **nav_arrays)
    write_json(output / "navigation_trials.json", trials)
    nll = test["nll_bps"]
    return {"test_nll_bps": nll if np.isfinite(nll) else "Infinity",
            "test_nll_after_64_bps": test["nll_after_64_bps"], **graph, **nav}
