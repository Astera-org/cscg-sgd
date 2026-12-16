"""The study's corpora: training, validation, calibration and test walks with exact pixels, and the task bank."""
from __future__ import annotations

import gc
import json
from dataclasses import asdict
from pathlib import Path

import msgspec
import numpy as np

from .files import read_json, save_arrays, save_frames, write_json

CONFIG = Path(__file__).resolve().parent / 'settings.json'
SPLITS = {'validation': (10000, 16), 'calibration': (20000, 64), 'test': (30000, 32)}   # seed offset, walks of 512


def resolved(seed):
    """Load the data collection, evaluation and model settings for one training seed."""
    from warpcraft_eval.collect import TrainDataConfig
    from warpcraft_eval.config import maze_dynamics
    from warpcraft_eval.eval_data import EvalDataConfig

    settings = read_json(CONFIG)
    dynamics = maze_dynamics(**settings["dynamics"], unlit=False, max_steps=settings["max_actions"] + 50)
    evaluation = msgspec.convert(settings["eval"], type=EvalDataConfig)
    train = msgspec.convert(settings["train"] | {"seed": seed}, type=TrainDataConfig)
    return evaluation, train, dynamics, settings["model"] | {"seed": seed}


def recorded_dynamics(configuration):
    """The dynamics a corpus was rendered under, from its configuration.json."""
    from warpcraft_eval.config import DynamicsConfig
    return msgspec.convert(configuration['dynamics'], type=DynamicsConfig)


def collect(output, env_id, seed):
    from warpcraft_eval.collect import collect_training_data
    from warpcraft_eval.env_adapter import MazeEnv
    from warpcraft_eval.eval_data import build_eval_data
    from warpcraft_eval.levels import MazeLevel, bank_path, load_benchmark_level
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    evaluation, train, dynamics, params = resolved(seed)
    level = load_benchmark_level(env_id, str(bank_path(env_id)))
    assert isinstance(level, MazeLevel), env_id
    save_arrays(output / 'geometry.npz', grid=level.grid, grid_origin=np.asarray(level.grid_origin),
                cell_scale=np.asarray(level.cell_scale), floor_z=np.asarray(level.floor_z),
                target_cells=np.asarray(level.target_cells), spawn_cell=np.asarray(level.spawn_cell))

    def factory(lvl, dyn):
        return MazeEnv.from_level(lvl, config=dyn, bank_path=str(bank_path(env_id)), env_id=env_id)

    splits = {'train': train} | {split: msgspec.structs.replace(train, seed=seed + offset, n_walks=walks,
                                                                 steps_per_walk=512)
                                 for split, (offset, walks) in SPLITS.items()}
    for split, current in splits.items():
        data = collect_training_data(level, dynamics, current, bank_path=str(bank_path(env_id)),
                                     env_id=env_id, gpu_ids=None)
        save_frames(output / f'{split}_frames.npz', data.frames)
        arrays = {key: getattr(data, key) for key in ('actions', 'step', 'walk_ids', 'v_fwd', 'v_turn', 'controls')}
        save_arrays(output / f'{split}_observations.npz', **{k: v for k, v in arrays.items() if v is not None})
        save_arrays(output / f'{split}_truth.npz', poses=data.poses)
        if split == 'train':
            for trial in build_eval_data(factory, level, evaluation, dynamics, env_id=env_id, training=data):
                record = asdict(trial)
                pictures = {k: record.pop(k) for k in ('start_obs', 'goal_obs', 'start_pose', 'goal_pose')}
                save_arrays(output / 'tasks' / f'{trial.trial_id:03d}.npz', **pictures)
                write_json(output / 'tasks' / f'{trial.trial_id:03d}.json', record)
        print(json.dumps({'stage': 'collect', 'split': split, 'frames': len(data.frames)}), flush=True)
        del data
        gc.collect()
    write_json(output / 'configuration.json', {
        'env_id': env_id, 'seed': seed, 'splits': {k: msgspec.to_builtins(v) for k, v in splits.items()},
        'dynamics': msgspec.to_builtins(dynamics), 'eval': msgspec.to_builtins(evaluation), 'model_params': params})
