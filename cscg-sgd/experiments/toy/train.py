"""Instrumented single-device training, with complete parameter/Adam saves."""
from __future__ import annotations

import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from algorithms.cscg.cscg_sgd import (
    _make_hard_chunk_loss,
    _renorm,
    build_transition_support,
    transition_matrix_from_u,
)
from common import read_json, write_json
from evaluate import score_split

TINY = np.finfo(np.float32).tiny
RADIUS = 2.0   # square-root rows on the sphere |u| = 2, isometric to the simplex with the Fisher-Rao metric


def support_for(data, clones, n_actions):
    mask = np.ones(len(data["observations"]) - 1, dtype=bool)
    mask[np.cumsum(data["lengths"])[:-1] - 1] = False
    return build_transition_support(observations=data["observations"], actions=data["actions"],
                                    n_clones=clones, n_actions=n_actions,
                                    sparse_transition_support=True, valid_transition_mask=mask)


def initialize(seed, support, tau):
    key, init_key = jax.random.split(jax.random.PRNGKey(seed))
    support_j = jnp.asarray(support)
    concentration = tau / jnp.maximum(support_j.sum(axis=-1, keepdims=True), 1)
    gamma = jax.random.gamma(init_key, jnp.broadcast_to(concentration, support.shape), dtype=jnp.float32)
    u = jnp.sqrt(jnp.maximum(gamma, TINY)) * support_j
    T = transition_matrix_from_u(u, support_j)
    logits = jnp.where(support_j, jnp.log(jnp.maximum(T, TINY)), 0.0)
    return u, logits, T, key


def transition(parameters, support, coordinates):
    if coordinates == "square":
        return transition_matrix_from_u(parameters, support)
    return jax.nn.softmax(jnp.where(support, parameters, jnp.finfo(jnp.float32).min), axis=-1)


def chunk_order(key, lengths, chunk_len, batch_size, n_steps):
    offsets = np.r_[0, np.cumsum(lengths)].astype(np.int32)
    if len(lengths) == 1:
        starts = jax.vmap(lambda i: jax.random.randint(jax.random.fold_in(key, i),
                         (batch_size,), 0, int(lengths[0]) - chunk_len))(jnp.arange(1, n_steps + 1))
    else:
        valid_starts = np.concatenate([np.arange(start, end - chunk_len, dtype=np.int32)
                                       for start, end in zip(offsets[:-1], offsets[1:], strict=True)])
        allowed = jnp.asarray(valid_starts)
        starts = jax.vmap(lambda i: allowed[jax.random.randint(jax.random.fold_in(key, i),
                         (batch_size,), 0, len(valid_starts))])(jnp.arange(1, n_steps + 1))
    return np.asarray(starts)


def make_step(data, clones, support, config, coordinates):
    lr = config["learning_rate"]
    schedule = (optax.cosine_decay_schedule(lr, max(config["n_steps"], 1))
                if config["schedule"] == "cosine" else optax.constant_schedule(lr))
    optimizer = optax.adam(schedule, b1=0.9, b2=0.999, eps=config.get("adam_eps", 1e-8), eps_root=0.0)
    loss = _make_hard_chunk_loss(clones, int(clones.sum()),
                                jnp.asarray(data["observations"]), jnp.asarray(data["actions"]),
                                config["chunk_len"], config["batch_size"], config["usage_reg"], True)
    support_j = jnp.asarray(support)

    def objective(parameters, starts):
        return loss(transition(parameters, support_j, coordinates), starts)

    @jax.jit
    def step(parameters, state, starts):
        (value, nll), gradients = jax.value_and_grad(objective, has_aux=True)(parameters, starts)
        updates, state = optimizer.update(gradients, state, parameters)
        parameters = optax.apply_updates(parameters, updates)
        healthy = (jnp.isfinite(nll) & jnp.all(jnp.isfinite(gradients)) & jnp.all(jnp.isfinite(parameters))
                   & jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(state)])))
        if coordinates == "square":
            parameters = RADIUS * _renorm(parameters, support_j)
        return parameters, state, value, nll, healthy
    return step, optimizer


def save_gradient_checkpoint(path, parameters, state, support, clones, coordinates, phase, step):
    leaves = jax.tree.leaves(state)
    arrays = {f"optimizer_{i:03d}": np.asarray(v) for i, v in enumerate(leaves)}
    arrays.update(parameters=np.asarray(parameters),
                  T=np.asarray(transition(parameters, jnp.asarray(support), coordinates)),
                  support=support, n_clones=clones,
                  pi=np.full(int(clones.sum()), 1 / int(clones.sum()), dtype=np.float32),
                  step=np.asarray(step), phase=np.asarray(phase))
    np.savez_compressed(path, **arrays)


def load_optimizer_state(checkpoint, optimizer, parameters):
    """Reconstruct the Optax optimizer state from its saved leaves."""
    template = optimizer.init(parameters)
    structure = jax.tree.structure(template)
    leaves = [jnp.asarray(checkpoint[f"optimizer_{i:03d}"])
              for i in range(len(jax.tree.leaves(template)))]
    return jax.tree.unflatten(structure, leaves)


def fit_gradient(data, validation, clones, n_actions, config, output):
    output = Path(output)
    coordinates = "square" if config["method"] == "cscg_sgd" else "softmax"
    support = support_for(data, clones, n_actions)
    u, logits, T0, key = initialize(config["seed"], support, config["init_tau"])
    parameters = RADIUS * _renorm(u, jnp.asarray(support)) if coordinates == "square" else logits
    if config.get("parent_run_id"):   # continue the parent's selected endpoint with a fresh Adam state
        parent = output.parent / config["parent_run_id"]
        selected_parent = read_json(parent / "training.json")["selected"]["checkpoint"]
        checkpoint = np.load(parent / selected_parent)
        np.testing.assert_array_equal(support, checkpoint["support"])
        np.testing.assert_array_equal(clones, checkpoint["n_clones"])
        parameters = jnp.asarray(checkpoint["parameters"])
        T0 = checkpoint["T"]
        u = parameters if coordinates == "square" else jnp.sqrt(jnp.asarray(T0))
        logits = parameters if coordinates == "softmax" else jnp.where(support, jnp.log(jnp.maximum(T0, TINY)), 0.)
        key = jnp.asarray(np.load(parent / "initialization.npz")["chunk_key"])
    pi = np.full(int(clones.sum()), 1 / int(clones.sum()), dtype=np.float32)
    np.savez_compressed(output / "initialization.npz", u=np.asarray(u), logits=np.asarray(logits),
                        T=np.asarray(T0), chunk_key=np.asarray(key), support=support,
                        n_clones=clones, pi=pi, actual_initial_parameters=np.asarray(parameters))
    phases = [{k: config[k] for k in ("learning_rate", "n_steps", "schedule", "chunk_len", "batch_size")}
              | {"usage_reg": config.get("usage_reg", 0.0)}
              | ({"adam_eps": config["adam_eps"]} if "adam_eps" in config else {})]
    if config.get("shrink_steps", 0):
        phases.append(phases[0] | {"n_steps": config["shrink_steps"],
                                   "learning_rate": config["shrink_lr"], "usage_reg": config["shrink_reg"]})
    history, endpoints = [], []
    compile_s, training_s = 0.0, 0.0
    for phase, settings in enumerate(phases):
        write_json(output / f"phase_{phase}_config.json", settings)
        order = chunk_order(key, data["lengths"], settings["chunk_len"], settings["batch_size"], settings["n_steps"])
        np.savez_compressed(output / f"phase_{phase}_batches.npz", starts=order)
        step, optimizer = make_step(data, clones, support, settings, coordinates)
        state = optimizer.init(parameters)
        save_gradient_checkpoint(output / f"phase_{phase}_initial.npz", parameters, state, support, clones, coordinates, phase, 0)
        t0 = time.perf_counter()
        compiled = step.lower(parameters, state, jnp.asarray(order[0])).compile()
        compile_s += time.perf_counter() - t0
        losses, nlls = [], []
        phase_training_s = 0.0
        for start in range(0, settings["n_steps"], 100):
            begin = time.perf_counter()
            block_healthy = jnp.asarray(True)
            for i in range(start, min(start + 100, settings["n_steps"])):
                parameters, state, loss, nll, healthy = compiled(parameters, state, jnp.asarray(order[i]))
                block_healthy = block_healthy & healthy
                losses.append(loss)
                nlls.append(nll)
            parameters.block_until_ready()
            if not bool(block_healthy):
                raise FloatingPointError(f"Nonfinite gradient, parameters or Adam state in updates {start + 1}-{i + 1}")
            phase_training_s += time.perf_counter() - begin
            completed = min(start + 100, settings["n_steps"])
            if not np.isfinite(float(nlls[-1])):
                raise FloatingPointError("Nonfinite training objective")
            if completed % 500 == 0 or completed == settings["n_steps"]:
                T = np.asarray(transition(parameters, jnp.asarray(support), coordinates))
                validation_bps = score_split(T, pi, clones, validation)["nll_bps"]
                history.append({"phase": phase, "step": completed,
                                "training_s": training_s + phase_training_s,
                                "validation_bps": validation_bps,
                                "last_batch_nll_bps": float(nlls[-1])})
                write_json(output / "progress.json", history)
                print(history[-1], flush=True)
        training_s += phase_training_s
        np.savez_compressed(output / f"phase_{phase}_losses.npz",
                            objective=np.asarray(jnp.stack(losses)), nll_bps=np.asarray(jnp.stack(nlls)))
        checkpoint = output / f"phase_{phase}_final.npz"
        save_gradient_checkpoint(checkpoint, parameters, state, support, clones, coordinates, phase, settings["n_steps"])
        T = np.asarray(transition(parameters, jnp.asarray(support), coordinates))
        score = score_split(T, pi, clones, validation)
        np.savez_compressed(output / f"phase_{phase}_validation.npz", **score)
        endpoints.append({"checkpoint": checkpoint.name, "validation_bps": score["nll_bps"], "phase": phase})
    # Endpoint selection uses validation only; never access final test in fitting.
    selected = min(endpoints, key=lambda e: (e["validation_bps"], e["phase"]))
    chosen = np.load(output / selected["checkpoint"])
    info = {"coordinates": coordinates, "compile_s": compile_s, "training_s": training_s,
            "endpoints": endpoints, "selected": selected, "history": history}
    return chosen["T"], chosen["pi"], info


def load_tau():
    from algorithms.cscg import cscg_tau
    return cscg_tau


def fit_tau(data, validation, clones, n_actions, config, output):
    tau = load_tau()
    output = Path(output)
    support = support_for(data, clones, n_actions)
    _, _, T0, key = initialize(config["seed"], support, config["init_tau"])
    pi = np.full(int(clones.sum()), 1 / int(clones.sum()), dtype=np.float32)
    np.savez_compressed(output / "initialization.npz", T=np.asarray(T0), support=support,
                        n_clones=clones, pi=pi, initialization_key=np.asarray(key))
    original_builder = tau.build_transition_support
    tau.build_transition_support = lambda *args, **kwargs: support
    rows = []
    def progress(row):
        rows.append({"iteration": int(row.iteration), "train_bps": float(row.train_bps),
                     "iteration_elapsed_s": float(row.iteration_elapsed_s)})
        if row.iteration % 50 == 0:
            write_json(output / "progress.json", rows)
            print(rows[-1], flush=True)
    try:
        splits = int(sum(data["lengths"]) // config["em_segment_length"])
        assert all(int(n) % config["em_segment_length"] == 0 for n in data["lengths"])
        settings = dict(n_clones=clones, tau_init=config["init_tau"], tau_train=config["tau_train"],
                        sparse_transition_support=True, num_splits=splits, seed=config["seed"],
                        term_early=False, verbose_every=1)
        start = time.perf_counter()
        em_extra = {"em_backward_mode": config["em_backward_mode"]} if config.get("em_backward_mode") else {}
        result = tau.cscg_em(data["observations"], data["actions"],
                             tau.CscgEmConfig(**settings, **em_extra, n_iter=config["em_iterations"]),
                             n_observations=len(clones), n_actions=n_actions,
                             initial_T=np.asarray(T0), progress_callback=progress)
        training_s = time.perf_counter() - start
        np.savez_compressed(output / "em_final.npz", T=np.asarray(result.T), counts=np.asarray(result.counts),
                            n_clones=clones, support=support, pi=pi)
        score = score_split(result.T, pi, clones, validation)
        np.savez_compressed(output / "em_validation.npz", **score)
        endpoints = [{"checkpoint": "em_final.npz", "validation_bps": score["nll_bps"], "phase": 0}]
        em_history = np.asarray(result.train_bps_history)
        viterbi_history = np.array([])
        if config["viterbi_iterations"]:
            start = time.perf_counter()
            refined = tau.cscg_viterbi(data["observations"], data["actions"],
                                       tau.CscgViterbiConfig(**settings, n_iter=config["viterbi_iterations"]),
                                       n_observations=len(clones), n_actions=n_actions,
                                       initial_T=result.T)
            training_s += time.perf_counter() - start
            np.savez_compressed(output / "viterbi_final.npz", T=np.asarray(refined.T),
                                n_clones=clones, support=support, pi=pi)
            score = score_split(refined.T, pi, clones, validation)
            np.savez_compressed(output / "viterbi_validation.npz", **score)
            endpoints.append({"checkpoint": "viterbi_final.npz", "validation_bps": score["nll_bps"], "phase": 1})
            viterbi_history = np.asarray(refined.viterbi_path_bps_history)
        np.savez_compressed(output / "losses.npz", em_bps=em_history, viterbi_bps=viterbi_history)
        write_json(output / "progress.json", rows)
        selected = min(endpoints, key=lambda e: (e["validation_bps"], e["phase"]))
        chosen = np.load(output / selected["checkpoint"])
        return chosen["T"], pi, {"training_s": training_s, "endpoints": endpoints, "selected": selected,
                                  "update_s": sum(r["iteration_elapsed_s"] for r in rows)}
    finally:
        tau.build_transition_support = original_builder
