"""gradCSCG: the authors' transition-learning recipe on the shared front end, on one GPU."""
from __future__ import annotations

import gc
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .files import read_json, save_arrays, write_json

NEG = -1e10
EPS = 1e-9
# Phase 0 (joint) and phase 1 (finalization: chunks are whole episodes; their room and corridor lengths).
JOINT = dict(steps=2000, lr=.03, chunk=256, batch=4, normalized=True, entropy=0., ramp=500)
FINAL = dict(lr=.01, batch=8, normalized=False, entropy=.001, ramp=0)
FINAL_STEPS = {'hard_square_10x10': 1250, 't_maze': 1000}


def likelihood(params, indices, log_evidence, actions, lengths):
    theta, pi_logits = params
    log_t = jnp.log(jax.nn.softmax(theta, axis=-1) + EPS)
    log_pi = jnp.log(jax.nn.softmax(pi_logits) + EPS)
    alpha = log_pi[indices[:, 0]] + log_evidence[:, 0]

    def step(alpha, inputs):
        source, destination, evidence, action, active = inputs
        block = log_t[action[:, None, None], source[:, :, None], destination[:, None, :]]
        value = jax.scipy.special.logsumexp(alpha[:, :, None] + block, axis=1) + evidence
        return jnp.where(active[:, None], value, alpha), None

    active = jnp.arange(indices.shape[1] - 1)[None, :] < lengths[:, None] - 1
    alpha, _ = jax.lax.scan(jax.checkpoint(step), alpha,
                            (indices[:, :-1].transpose(1, 0, 2), indices[:, 1:].transpose(1, 0, 2),
                             log_evidence[:, 1:].transpose(1, 0, 2), actions[:, :-1].T, active.T))
    return jax.scipy.special.logsumexp(alpha, axis=-1)


def objective(params, indices, log_evidence, actions, lengths, ramp, normalized, entropy_weight):
    logp = likelihood(params, indices, log_evidence, actions, lengths)
    nll = -jnp.mean(logp / lengths) if normalized else -jnp.mean(logp)
    p = jax.nn.softmax(params[0], axis=-1)
    entropy = -jnp.mean(jnp.sum(p * jnp.log(jnp.maximum(p, 1e-8)), axis=-1))
    return ramp * nll + entropy_weight * entropy, -jnp.mean(logp / lengths) / jnp.log(2.)


def adam_init(params):
    zeros = jax.tree.map(jnp.zeros_like, params)
    return jnp.asarray(0, jnp.int32), zeros, zeros


def adam_update(params, grads, state, lr):
    count, m, v = state
    count = count + 1
    m = jax.tree.map(lambda m, g: m + (g - m) * .1, m, grads)
    v = jax.tree.map(lambda v, g: v + (jnp.square(g) - v) * .001, v, grads)
    alpha = lr * jnp.sqrt(1 - jnp.power(.999, count)) / (1 - jnp.power(.9, count))
    params = jax.tree.map(lambda p, m, v: p - alpha * m / (jnp.sqrt(v) + 1e-7), params, m, v)
    return params, (count, m, v)


def packed_evidence(perception, split, clones, hard=False):
    """Per frame, the clone ids of its evidence's symbols and their log evidence (NEG where absent)."""
    with np.load(Path(perception) / f'{split}_evidence.npz') as f:
        rows = f['row_ids']
        if hard:
            token = f['unique_emissions'][rows, None]
            weights = np.ones(token.shape, np.float32)
        else:
            token, weights = f['unique_top_ids'][rows], f['unique_top_weights'][rows]
    offsets = np.r_[0, np.cumsum(clones)].astype(np.int32)
    width = int(clones.max())
    indices = offsets[token, None] + np.arange(width, dtype=np.int32)
    valid = np.arange(width) < clones[token, None]
    values = np.broadcast_to(weights[:, :, None], valid.shape)
    logs = np.where(valid & (values > 0), np.log(np.maximum(values, np.finfo(np.float32).tiny)), NEG)
    indices = np.minimum(indices, int(clones.sum()) - 1)
    return indices.reshape(len(token), -1), logs.reshape(len(token), -1).astype(np.float32)


def batches(lengths, chunk, batch, steps, seed):
    """Epochs of shuffled within-episode chunks (start, length), as (steps, batch, 2)."""
    records = []
    for offset, length in zip(np.r_[0, np.cumsum(lengths)[:-1]], lengths):
        for start in range(0, length, chunk):
            size = min(chunk, length - start)
            if size >= 2:
                records.append((offset + start, size))
    records = np.asarray(records, np.int32)
    assert len(records) % batch == 0
    rng = np.random.default_rng(seed)
    result = []
    while len(result) < steps:
        result.extend(records[rng.permutation(len(records))].reshape(-1, batch, 2))
    return np.asarray(result[:steps])


def save_checkpoint(path, params, state, clones, step, losses):
    save_arrays(path, parameters=np.asarray(params[0]), pi_logits=np.asarray(params[1]), n_clones=clones,
                step=np.asarray(step), losses=np.asarray(losses),
                **{f'optimizer_{i:03d}': np.asarray(x) for i, x in enumerate(jax.tree.leaves(state))})


def fit(dataset, perception, output):
    dataset, perception, output = map(Path, (dataset, perception, output))
    output.mkdir(parents=True, exist_ok=True)
    configuration = read_json(perception / 'configuration.json')
    clones = np.load(perception / 'clones.npz')['n_clones']
    n = int(clones.sum()) + 1
    seed = configuration['seed']
    # Their initialization law: rows near uniform with a heavy sink column, tied across actions; pi ~ N(0, 1).
    key, pi_key = jax.random.split(jax.random.PRNGKey(seed))
    weights = 1 + .1 * jax.random.normal(key, (n, n - 1))
    weights = jnp.concatenate((weights, jnp.full((n, 1), 10.)), axis=1)
    params = (jnp.broadcast_to(jnp.log(weights + EPS)[None], (3, n, n)), jax.random.normal(pi_key, (n,)))
    del weights
    observations = np.load(dataset / 'train_observations.npz')
    walks, actions = observations['walk_ids'], observations['actions']
    lengths = np.diff(np.r_[0, np.flatnonzero(np.diff(walks)) + 1, len(walks)])
    phases = [JOINT, FINAL | dict(steps=FINAL_STEPS[configuration['env_id']], chunk=int(lengths.max()))]
    history = read_json(output / 'progress.json') if (output / 'progress.json').exists() else []
    for phase, settings in enumerate(phases):
        write_json(output / f'phase_{phase}.json', settings | {'schedule': 'constant', 'adam_epsilon': 1e-7})
        order = batches(lengths, settings['chunk'], settings['batch'], settings['steps'], seed + phase)
        indices, logs = packed_evidence(perception, 'train', clones, hard=phase == 1)
        state = adam_init(params)
        loss_history, start = [], 0
        checkpoints = sorted(output.glob(f'phase_{phase}_step_*.npz'))
        if checkpoints:
            with np.load(checkpoints[-1]) as saved:
                params = (jnp.asarray(saved['parameters']), jnp.asarray(saved['pi_logits']))
                structure = jax.tree.structure(state)
                state = jax.tree.unflatten(structure, [jnp.asarray(saved[f'optimizer_{i:03d}'])
                                                       for i in range(len(jax.tree.leaves(state)))])
                start, loss_history = int(saved['step']), list(saved['losses'])
        normalized, entropy = settings['normalized'], settings['entropy']

        def step(params, state, idx, evidence, act, length, ramp):
            (_, bps), grads = jax.value_and_grad(objective, has_aux=True)(params, idx, evidence, act, length, ramp,
                                                                         normalized, entropy)
            params, state = adam_update(params, grads, state, settings['lr'])
            finite = jnp.all(jnp.stack([jnp.isfinite(bps)] + [jnp.all(jnp.isfinite(x)) for x in
                                                             jax.tree.leaves((grads, params, state))]))
            return params, state, bps, finite

        train_step = jax.jit(step)
        elapsed = 0.
        for i in range(start, settings['steps']):
            starts, sizes = order[i, :, 0], order[i, :, 1]
            positions = starts[:, None] + np.minimum(np.arange(settings['chunk'])[None, :], sizes[:, None] - 1)
            ramp = min(1., i / settings['ramp']) if settings['ramp'] else 1.
            before = time.perf_counter()
            params, state, bps, finite = train_step(
                params, state, jnp.asarray(indices[positions]), jnp.asarray(logs[positions]),
                jnp.asarray(actions[positions]), jnp.asarray(sizes), jnp.asarray(ramp, jnp.float32))
            value = float(bps)
            elapsed += time.perf_counter() - before
            if not bool(finite):
                raise FloatingPointError(f'Nonfinite gradCSCG update at phase {phase}, update {i + 1}')
            loss_history.append(value)
            if i + 1 in {settings['steps'] // 2, settings['steps']}:
                name = f'phase_{phase}_step_{i + 1:06d}.npz'
                save_checkpoint(output / name, params, state, clones, i + 1, loss_history)
                row = {'phase': phase, 'step': i + 1, 'checkpoint': name, 'minibatch_bps': value,
                       'fit_s': elapsed, 'learning_rate': settings['lr'], 'loss_weight': ramp}
                history.append(row)
                write_json(output / 'progress.json', history)
                print(row, flush=True)
        (output / f"phase_{phase}_step_{settings['steps'] // 2:06d}.npz").unlink(missing_ok=True)
        del train_step, indices, logs, state
        jax.clear_caches()
        gc.collect()
    write_json(output / 'training.json', {'history': history,
                                          'final_checkpoint': f"phase_1_step_{phases[1]['steps']:06d}.npz"})
