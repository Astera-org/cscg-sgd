"""Evidence loading and the common held-out score: full independent episodes, uniform real-clone start, float64."""
from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np


def evidence(perception, split, sparse=False):
    data = np.load(Path(perception) / f'{split}_evidence.npz')
    if sparse or 'unique_dense' not in data:
        weights, ids = data['unique_top_weights'], data['unique_top_ids']
        clusters = len(np.load(Path(perception) / 'clones.npz')['n_clones'])
        unique = np.zeros((len(weights), clusters), dtype=weights.dtype)
        unique[np.arange(len(unique))[:, None], ids] = weights
    else:
        unique = data['unique_dense']
    return unique, data['row_ids']


def score(T, clones, dataset, perception, split):
    """Full independent-episode forward score, float64, including initial observations."""
    unique, row_ids = evidence(perception, split)
    observations = np.load(Path(dataset) / f'{split}_observations.npz')
    actions, walks = observations['actions'], observations['walk_ids']
    lengths = np.diff(np.r_[0, np.flatnonzero(np.diff(walks)) + 1, len(walks)])
    if not np.all(lengths == lengths[0]):
        raise ValueError('Scorer currently expects equal episode lengths')
    width = int(lengths[0])
    emission = np.repeat(np.arange(len(clones)), clones)
    with jax.enable_x64():
        @jax.jit
        def evaluate(matrix, soft, ids, acts):
            lik = soft[ids[:, 0]][:, emission]
            p0 = lik.sum(axis=1) / len(emission)
            alpha = lik / lik.sum(axis=1, keepdims=True)
            def update(alpha, inputs):
                token, action = inputs
                preds = jnp.stack([alpha @ matrix[a] for a in range(3)])
                raw = preds[action, jnp.arange(len(alpha))] * soft[token][:, emission]
                probability = raw.sum(axis=1)
                return raw / probability[:, None], jnp.log(probability)
            _, logps = jax.lax.scan(update, alpha, (ids[:, 1:].T, acts[:, :-1].T))
            return jnp.log(p0) + logps.sum(axis=0)
        logps = np.asarray(evaluate(jnp.asarray(T, dtype=jnp.float64), jnp.asarray(unique, dtype=jnp.float64),
                      jnp.asarray(row_ids.reshape(-1, width)), jnp.asarray(actions.reshape(-1, width))))
    return {'log_likelihood': logps, 'lengths': lengths, 'nll_bps': -logps.sum() / (lengths.sum() * np.log(2))}
