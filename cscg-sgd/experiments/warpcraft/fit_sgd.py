"""Fit square-root and softmax transition models in two phases."""
from __future__ import annotations

import gc
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import jax
import numpy as np

from algorithms.cscg.cscg_sgd import CscgSgdConfig

from .files import read_json, save_arrays, write_json
from .perception import materialize_evidence
from .trainer import cscg_sgd

PARAMETERIZATION = {'sgd': 'square', 'softmax': 'softmax'}
RATES = {'sgd': (0.5, 0.05), 'softmax': (0.25, 0.025)}   # Adam's peak rates on u (|u| = 2) or on the logits
RESUME_EVERY = 100   # updates between resume checkpoints (removed once a phase completes)


def fit(dataset, perception, output, method):
    dataset, perception, output = map(Path, (dataset, perception, output))
    output.mkdir(parents=True, exist_ok=True)
    params = read_json(perception / 'configuration.json')['model_params']
    parameterization = PARAMETERIZATION[method]
    clones = np.load(perception / 'clones.npz')['n_clones']
    support = np.load(perception / 'observation_support.npz')['support']
    support = np.repeat(np.repeat(support, clones, axis=1), clones, axis=2)
    save_arrays(output / 'support.npz', support=support, n_clones=clones)
    obs = np.load(dataset / 'train_observations.npz')
    walk_ids = obs['walk_ids']
    lengths = np.diff(np.r_[0, np.flatnonzero(np.diff(walk_ids)) + 1, len(walk_ids)])
    phases = [(params['cscg_steps'], RATES[method][0], 0.),
              (params['shrink_steps'], RATES[method][1], params['shrink_usage_reg'])]
    history = read_json(output / 'progress.json') if (output / 'progress.json').exists() else []
    warm = None
    with tempfile.TemporaryDirectory(prefix='fit-') as temporary:
        soft = materialize_evidence(perception, 'train', Path(temporary) / 'soft.f32')
        for phase, (steps, rate, usage_reg) in enumerate(phases):
            cfg = CscgSgdConfig(
                n_clones=clones, learning_rate=rate, n_steps=steps, usage_reg=usage_reg,
                batch_size=params['cscg_batch_size'], data_parallel=params['cscg_data_parallel'],
                chunk_len=params['cscg_chunk_len'], init_tau=params['cscg_init_tau'],
                sparse_transition_support=params['cscg_sparse_transition_support'],
                soft_active_threshold=params['cscg_soft_active_threshold'], schedule='cosine',
                renorm=True, seed=params['seed'], verbose_every=params['cscg_verbose_every'], compute_usage=False,
            )
            write_json(output / f'phase_{phase}.json', asdict(cfg) | {'n_clones': clones.tolist(),
                                                                      'parameterization': parameterization})
            resume, losses = None, []
            checkpoints = sorted(output.glob(f'phase_{phase}_step_*.npz'))
            if checkpoints:
                with np.load(checkpoints[-1]) as saved:
                    resume = {'iteration': int(saved['step']), 'u': saved['parameters'], 'key': saved['key'],
                              'optimizer_leaves': [saved[k] for k in sorted(saved.files) if k.startswith('optimizer_')],
                              'losses': saved['losses']}
                    losses = list(map(float, saved['losses']))
            if phase and parameterization == 'square':
                # A degenerate row restarts uniformly over its allowed destinations.
                norms = np.einsum("aij,aij->ai", warm, warm, dtype=np.float32, optimize=True)
                for action, state in np.argwhere(~np.isfinite(norms) | (norms <= 0)):
                    mask = support[action, state]
                    if not np.any(mask):
                        raise ValueError("Warm-start row has no supported destinations.")
                    if not warm.flags.writeable:
                        warm = np.array(warm, copy=True)
                    warm[action, state] = mask.astype(np.float32) / np.sqrt(np.count_nonzero(mask))
            started = time.perf_counter()

            def record(state):
                iteration = state['iteration']
                if state['nll'] is not None:
                    losses.append(float(state['nll']))
                if iteration % RESUME_EVERY == 0 or iteration == steps:
                    name = f'phase_{phase}_step_{iteration:06d}.npz'
                    if not (output / name).exists():
                        save_arrays(output / name, parameters=np.asarray(state['u']), key=np.asarray(state['key']),
                                    n_clones=clones, step=np.asarray(iteration), losses=np.asarray(losses),
                                    **{f'optimizer_{i:03d}': np.asarray(x)
                                       for i, x in enumerate(jax.tree.leaves(state['opt_state']))})
                        row = {'phase': phase, 'step': iteration, 'checkpoint': name,
                               'minibatch_bps': losses[-1] if losses else None,
                               'elapsed_s': time.perf_counter() - started}
                        history.append(row)
                        write_json(output / 'progress.json', history)
                        print(row, flush=True)

            result = cscg_sgd(soft, obs['actions'], cfg, n_observations=len(clones), n_actions=3,
                              sequence_lengths=lengths, transition_support=support, checkpoint_callback=record,
                              resume_checkpoint=resume, parameterization=parameterization,
                              initial_u=warm if parameterization == 'square' else None,
                              initial_logits=warm if parameterization == 'softmax' else None)
            warm = np.asarray(result.u)
            save_arrays(output / f'phase_{phase}_losses.npz', nll_bps=result.train_loss_history)
            for path in output.glob(f'phase_{phase}_step_*.npz'):
                if path.name != f'phase_{phase}_step_{steps:06d}.npz':
                    path.unlink()
            del result, resume
            jax.clear_caches()
            gc.collect()
    write_json(output / 'training.json', {'history': history, 'final_checkpoint': f'phase_1_step_{phases[1][0]:06d}.npz'})
