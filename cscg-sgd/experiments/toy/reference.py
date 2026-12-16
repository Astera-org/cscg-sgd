"""Fit the dense softmax gradCSCG baseline with a sink state and Keras-style Adam updates."""
from __future__ import annotations

import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from algorithms.cscg.cscg_sgd import _renorm, transition_matrix_from_u
from common import write_json
from evaluate import score_split


def transition_probabilities(theta, coordinates):
    return transition_matrix_from_u(theta) if coordinates == "square" else jax.nn.softmax(theta, axis=-1)


def keras_adam_init(params):
    return (jnp.asarray(0, dtype=jnp.int32), jax.tree.map(jnp.zeros_like, params),
            jax.tree.map(jnp.zeros_like, params))


def keras_adam_update(params, gradients, state, learning_rate):
    count, first, second = state
    count = count + 1
    first = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, first, gradients)
    second = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g * g, second, gradients)
    alpha = learning_rate * jnp.sqrt(1 - 0.999 ** count) / (1 - 0.9 ** count)
    updated = jax.tree.map(lambda p, m, v: p - alpha * m / (jnp.sqrt(v) + 1e-7), params, first, second)
    return updated, (count, first, second)


def sequence_objective(params, obs, actions, lengths, clones, *, normalized, entropy_weight=0.0, coordinates="softmax"):
    """Evaluate the batched hard-symbol negative log likelihood with a probability floor of 1e-9."""
    theta, pi_logits = params
    probabilities = transition_probabilities(theta, coordinates)
    T = probabilities + 1e-9
    pi = jax.nn.softmax(pi_logits) + 1e-9
    starts = jnp.asarray(np.r_[0, np.cumsum(clones)], dtype=jnp.int32)
    max_c = int(max(clones))
    ids = jnp.minimum(starts[:-1, None] + jnp.arange(max_c)[None, :], theta.shape[-1] - 1)
    valid = jnp.arange(max_c)[None, :] < jnp.asarray(clones)[:, None]
    initial = pi[ids[obs[:, 0]]] * valid[obs[:, 0]]
    initial_probability = initial.sum(axis=-1)
    initial_alpha = initial / initial_probability[:, None]
    def advance(alpha, inputs):
        action, old, new, active = inputs
        block = T[action[:, None, None], ids[old, :, None], ids[new, None, :]]
        raw = jnp.einsum("bi,bij->bj", alpha, block) * valid[new]
        probability = raw.sum(axis=-1)
        nxt = raw / jnp.maximum(probability, jnp.finfo(jnp.float32).tiny)[:, None]
        return jnp.where(active[:, None], nxt, alpha), jnp.where(active, -jnp.log(probability), 0)
    active = jnp.arange(obs.shape[1] - 1)[None, :] < lengths[:, None] - 1
    _, costs = jax.lax.scan(jax.checkpoint(advance), initial_alpha,
                           (actions[:, :-1].T, obs[:, :-1].T, obs[:, 1:].T, active.T))
    totals = -jnp.log(initial_probability) + costs.sum(axis=0)
    loss = jnp.mean(totals / lengths) if normalized else jnp.mean(totals)
    if entropy_weight:
        safe = jnp.clip(probabilities, 1e-8, 1.0)
        loss += entropy_weight * jnp.mean(-jnp.sum(safe * jnp.log(safe), axis=-1))
    return loss, jnp.mean(totals / lengths) / jnp.log(2.)


def anchor_initialization(seed, real_states, n_actions):
    weight_key, pi_key = jax.random.split(jax.random.PRNGKey(seed))
    weights = 1.0 + 0.1 * jax.random.normal(weight_key, (real_states + 1, real_states))
    weights = jnp.concatenate([weights, jnp.full((real_states + 1, 1), 10.)], axis=1)
    theta = jnp.repeat(jnp.log(weights + 1e-9)[None], n_actions, axis=0)
    return theta, jax.random.normal(pi_key, (real_states + 1,))


def record_batches(episode_lengths, chunk_length, batch_size, iterations, seed):
    records = []
    offset = 0
    for length in episode_lengths:
        width = chunk_length or int(length)
        records.extend((start, min(width, offset + int(length) - start))
                       for start in range(offset, offset + int(length), width)
                       if offset + int(length) - start >= 2)
        offset += int(length)
    records = np.asarray(records, dtype=np.int32)
    effective_batch = min(batch_size, len(records))
    assert len(records) % effective_batch == 0
    rng = np.random.default_rng(seed)
    batches = []
    while len(batches) < iterations:
        epoch = records[rng.permutation(len(records))]
        for start in range(0, len(epoch), effective_batch):
            batches.append(epoch[start:start + effective_batch])
            if len(batches) == iterations:
                break
    return np.stack(batches)


def save_anchor(path, params, optimizer, clones, phase, iteration, coordinates="softmax"):
    count, first, second = optimizer
    np.savez_compressed(path, transition_logits=np.asarray(params[0]), pi_logits=np.asarray(params[1]),
                        T=np.asarray(transition_probabilities(params[0], coordinates)), coordinates=coordinates,
                        pi=np.asarray(jax.nn.softmax(params[1])), n_clones=clones,
                        adam_count=np.asarray(count), adam_m_T=np.asarray(first[0]), adam_m_pi=np.asarray(first[1]),
                        adam_v_T=np.asarray(second[0]), adam_v_pi=np.asarray(second[1]),
                        phase=np.asarray(phase), iteration=np.asarray(iteration))


def fit_reference(data, validation, clones, n_actions, config, output):
    output = Path(output)
    real_states = int(clones.sum())
    params = anchor_initialization(config["seed"], real_states, n_actions)
    coordinates, lr_scale = config.get("coordinates", "softmax"), float(config.get("anchor_lr_scale", 1.0))
    if coordinates == "square":  # the same initial probabilities, as square roots on the sphere |u| = 2
        params = (2.0 * jnp.sqrt(jax.nn.softmax(params[0], axis=-1)), params[1])
    dense = jnp.ones(params[0].shape, dtype=bool)
    # Include the ancillary state's never-observed symbol in block indexing.
    with_sink = tuple(int(c) for c in np.r_[clones, 1])
    episodes = [10000] * (len(data["observations"]) // 10000)
    assert sum(episodes) == len(data["observations"])
    settings = [
        {"iterations": config.get("anchor_joint_steps", 2000), "chunk": 256,
         "batch": 4, "learning_rate": 0.03, "anneal": 500,
         "normalized": True, "entropy": 0.0},
        {"iterations": config.get("anchor_finalize_steps", 1250), "chunk": 0,
         "batch": 8, "learning_rate": 0.01, "anneal": 0,
         "normalized": False, "entropy": 0.001},
    ]
    history, endpoints = [], []
    elapsed, compile_s = 0., 0.
    for phase, options in enumerate(settings):
        write_json(output / f"anchor_phase_{phase}.json", options | {"episode_lengths": episodes})
        batches = record_batches(episodes, options["chunk"], options["batch"], options["iterations"], config["seed"] + 1000 * phase)
        np.savez_compressed(output / f"anchor_phase_{phase}_batches.npz", records=batches)
        max_length = int(batches[:, :, 1].max())
        all_obs, all_actions = jnp.asarray(data["observations"]), jnp.asarray(data["actions"])
        @jax.jit
        def step(params, optimizer, records, scale):
            positions = records[:, :1] + jnp.arange(max_length)[None, :]
            positions = jnp.minimum(positions, len(data["observations"]) - 1)
            obs, actions = all_obs[positions], all_actions[positions]
            def objective(p):
                loss, nll = sequence_objective(p, obs, actions, records[:, 1], with_sink, coordinates=coordinates,
                                               normalized=options["normalized"], entropy_weight=options["entropy"])
                return scale * loss, nll
            (_, nll), grads = jax.value_and_grad(objective, has_aux=True)(params)
            params, optimizer = keras_adam_update(params, grads, optimizer, lr_scale * options["learning_rate"])
            if coordinates == "square":
                params = (2.0 * _renorm(params[0], dense), params[1])
            return params, optimizer, nll
        optimizer = keras_adam_init(params)
        save_anchor(output / f"anchor_phase_{phase}_initial.npz", params, optimizer, clones, phase, 0, coordinates)
        start = time.perf_counter()
        compiled = step.lower(params, optimizer, jnp.asarray(batches[0]), jnp.asarray(1., dtype=jnp.float32)).compile()
        compile_s += time.perf_counter() - start
        losses = []
        for chunk_start in range(0, options["iterations"], 100):
            start = time.perf_counter()
            for i in range(chunk_start, min(chunk_start + 100, options["iterations"])):
                scale = min(1., i / options["anneal"]) if options["anneal"] else 1.
                params, optimizer, nll = compiled(params, optimizer, jnp.asarray(batches[i]), jnp.asarray(scale, dtype=jnp.float32))
                losses.append(nll)
            params[0].block_until_ready()
            elapsed += time.perf_counter() - start
            done = min(chunk_start + 100, options["iterations"])
            history.append({"phase": phase, "step": done, "training_s": elapsed, "last_batch_bps": float(losses[-1])})
            write_json(output / "progress.json", history)
            print(history[-1], flush=True)
        np.savez_compressed(output / f"anchor_phase_{phase}_losses.npz", nll_bps=np.asarray(jnp.stack(losses)))
        checkpoint = output / f"anchor_phase_{phase}_final.npz"
        save_anchor(checkpoint, params, optimizer, clones, phase, options["iterations"], coordinates)
        score = score_split(transition_probabilities(params[0], coordinates), jax.nn.softmax(params[1]), clones, validation)
        np.savez_compressed(output / f"anchor_phase_{phase}_validation.npz", **score)
        endpoints.append({"checkpoint": checkpoint.name, "validation_bps": score["nll_bps"], "phase": phase})
    selected = min(endpoints, key=lambda e: (e["validation_bps"], e["phase"]))
    chosen = np.load(output / selected["checkpoint"])
    return chosen["T"], chosen["pi"], {"training_s": elapsed, "compile_s": compile_s,
        "endpoints": endpoints, "selected": selected, "history": history,
        "adaptation": "Fixed symbols, dense softmax transitions, a sink state, learned initial probabilities and Keras-style Adam."}
