"""Recover fitted transition matrices and compute calibration statistics for the clone graph."""
from __future__ import annotations

import gc
import json
import tempfile
from dataclasses import asdict
from pathlib import Path

import jax
import jax.numpy as jnp
import msgspec
import numpy as np

from .dependencies import visual_adapter
from .data import recorded_dynamics
from .files import read_json, save_arrays, write_json
from .layouts import graph_layout
from .scoring import evidence, score


def endpoint_transitions(fit, phase, method):
    """The real-clone transition matrix of a fit's phase endpoint, and its clone counts."""
    from algorithms.cscg.cscg_sgd import transition_matrix_from_u

    from .trainer import transition_matrix_from_logits
    checkpoint = sorted(Path(fit).glob(f'phase_{phase}_step_*.npz'))[-1]
    with np.load(checkpoint) as saved:
        clones = saved['n_clones']
        if method == 'gradcscg':
            return np.asarray(jax.nn.softmax(jnp.asarray(saved['parameters']), axis=-1)[:, :-1, :-1]), clones
        support = jnp.asarray(np.load(Path(fit) / 'support.npz')['support'])
        transition = transition_matrix_from_u if method == 'sgd' else transition_matrix_from_logits
        return np.asarray(transition(jnp.asarray(saved['parameters']), support)), clones


def graph_readout(matrix, clones, dataset, perception, output):
    """Calibration filtering posteriors summarized per clone: expected visits, and the mean, covariance and heading of the true poses weighted by them (poses are used only after filtering); plus a topology-only layout."""
    unique, row_ids = evidence(perception, 'calibration')
    observations = np.load(Path(dataset) / 'calibration_observations.npz')
    truth = np.load(Path(dataset) / 'calibration_truth.npz')['poses']
    walks = observations['walk_ids']
    lengths = np.diff(np.r_[0, np.flatnonzero(np.diff(walks)) + 1, len(walks)])
    assert np.all(lengths == lengths[0])
    width = int(lengths[0])
    tokens = row_ids.reshape(-1, width)
    actions = observations['actions'].reshape(-1, width)
    emissions = np.repeat(np.arange(len(clones)), clones)
    states = len(emissions)
    occupancy = np.zeros(states, np.float64)
    sums = np.zeros((states, 2), np.float64)
    squares = np.zeros((states, 2, 2), np.float64)
    headings = np.zeros((states, 2), np.float64)
    host_matrix = np.asarray(matrix)
    with jax.enable_x64():
        matrix = jnp.asarray(matrix, dtype=jnp.float64)
        soft = jnp.asarray(unique, dtype=jnp.float64)

        @jax.jit
        def posterior(matrix, soft, ids, acts):
            lik = soft[ids[:, 0]][:, emissions]
            alpha = lik / lik.sum(axis=1, keepdims=True)

            def update(alpha, inputs):
                token, action = inputs
                predictions = jnp.stack([alpha @ matrix[a] for a in range(3)])
                raw = predictions[action, jnp.arange(len(alpha))] * soft[token][:, emissions]
                next_alpha = raw / raw.sum(axis=1, keepdims=True)
                return next_alpha, next_alpha.astype(jnp.float32)
            _, tail = jax.lax.scan(update, alpha, (ids[:, 1:].T, acts[:, :-1].T))
            return jnp.concatenate((alpha[:, None].astype(jnp.float32), tail.transpose(1, 0, 2)), axis=1)

        for start in range(0, len(tokens), 16):
            p = np.asarray(posterior(matrix, soft, jnp.asarray(tokens[start:start + 16]),
                                     jnp.asarray(actions[start:start + 16]))).reshape(-1, states).astype(np.float64)
            if not np.isfinite(p).all():
                raise FloatingPointError('Nonfinite calibration posterior')
            poses = truth[start * width:start * width + len(p)].astype(np.float64)
            occupancy += p.sum(axis=0)
            sums += p.T @ poses[:, :2]
            squares += (p.T @ (poses[:, :2, None] * poses[:, None, :2]).reshape(-1, 4)).reshape(-1, 2, 2)
            headings += p.T @ np.c_[np.cos(poses[:, 3]), np.sin(poses[:, 3])]
            del p
    mean = np.divide(sums, occupancy[:, None], out=np.full_like(sums, np.nan), where=occupancy[:, None] > 0)
    covariance = np.divide(squares, occupancy[:, None, None], out=np.zeros_like(squares),
                           where=occupancy[:, None, None] > 0) - mean[:, :, None] * mean[:, None, :]
    save_arrays(output / 'graph_nodes.npz', occupancy=occupancy, mean_xy=mean, covariance_xy=covariance,
                heading_resultant=headings, state_emission=emissions, active=occupancy >= 1.,
                physical_layout=mean, **graph_layout(host_matrix, occupancy >= 1.))


def evaluate(dataset, perception, fit, phase, method, output):
    from warpcraft_eval.eval_data import EvalDataConfig, EvalTrial
    from warpcraft_eval.env_adapter import MazeEnv
    from warpcraft_eval.harness import _score_trial, _trial_engine_noise_seed, _trial_noise_rngs
    from warpcraft_eval.levels import bank_path, load_benchmark_level
    from warpcraft_eval.simulate import simulate_online
    dataset, perception, fit, output = map(Path, (dataset, perception, fit, output))
    output.mkdir(parents=True, exist_ok=True)
    configuration = read_json(perception / 'configuration.json')
    env_id = configuration['env_id']
    dynamics = recorded_dynamics(configuration)
    eval_config = msgspec.convert(configuration['eval'], type=EvalDataConfig)
    level = load_benchmark_level(env_id, str(bank_path(env_id)))

    def factory(lvl, dyn):
        return MazeEnv.from_level(lvl, config=dyn, bank_path=str(bank_path(env_id)), env_id=env_id)

    matrix, clones = endpoint_transitions(fit, phase, method)
    results = []
    with tempfile.TemporaryDirectory(prefix='evaluate-') as temporary:
        planner = visual_adapter().build_planner(matrix, clones, dataset, perception, Path(temporary), method)
        for task in sorted((dataset / 'tasks').glob('*.json')):
            folder = output / 'trials' / task.stem
            if (folder / 'result.json').exists():
                results.append(read_json(folder / 'result.json'))
                continue
            arrays = dict(np.load(task.with_suffix('.npz')))
            trial = EvalTrial(**read_json(task), **arrays)
            current = msgspec.structs.replace(dynamics, noise_seed=_trial_engine_noise_seed(dynamics, trial))
            rollout = simulate_online(factory, level, trial, planner, current, record_frames=False,
                                      noise_rngs=_trial_noise_rngs(eval_config, trial), max_actions=500,
                                      navigation_control_mode='discrete', v_fwd_noise_std=eval_config.v_fwd_noise_std,
                                      v_turn_noise_std=eval_config.v_turn_noise_std)
            result = asdict(_score_trial(level, trial, rollout, dynamics))
            result.update(stopped=rollout.stopped, min_distance_m=float(rollout.min_distance_m),
                          termination='planner_stop' if rollout.stopped else
                          'action_budget' if len(rollout.actions) == 500 else 'environment_done')
            save_arrays(folder / 'trajectory.npz', actions=rollout.actions, poses=rollout.pose_path,
                        native_poses=rollout.topdown_pose_path, final_pose=rollout.final_pose, **arrays)
            write_json(folder / 'result.json', result)
            results.append(result)
            print(json.dumps({'stage': 'navigate', **result}), flush=True)
        model = planner.planner._require_model()
        graph_readout(model.transition_matrix, model.n_clones, dataset, perception, output)
        for split in ('validation', 'test'):
            save_arrays(output / f'{split}_score.npz',
                        **score(model.transition_matrix, model.n_clones, dataset, perception, split))
    write_json(output / 'summary.json', {'trials': len(results), 'successes': sum(r['success'] for r in results),
                                         'success_rate': float(np.mean([r['success'] for r in results])),
                                         'results': results})
    gc.collect()
