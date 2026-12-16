"""High-resolution renders at the tasks' start and goal viewpoints, for figures only (never model inputs)."""
from __future__ import annotations

from pathlib import Path

import msgspec
import numpy as np

from .data import recorded_dynamics
from .files import read_json, save_arrays, save_frames, write_json


def capture_views(dataset, output, resolution=512):
    from warpcraft_eval.env_adapter import MazeEnv
    from warpcraft_eval.levels import bank_path, load_benchmark_level
    dataset, output = Path(dataset), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    configuration = read_json(dataset / 'configuration.json')
    dynamics = msgspec.structs.replace(recorded_dynamics(configuration), render_width=resolution,
                                       render_height=resolution)
    env_id = configuration['env_id']
    level = load_benchmark_level(env_id, str(bank_path(env_id)))
    env = MazeEnv.from_level(level, config=dynamics, bank_path=str(bank_path(env_id)), env_id=env_id)
    pictures, poses, identities = [], [], []
    try:
        env.reset()
        for task in sorted((dataset / 'tasks').glob('*.json')):
            arrays = np.load(task.with_suffix('.npz'))
            for kind in ('start', 'goal'):
                pose = arrays[kind + '_pose']
                env.teleport(x=float(pose[0]), y=float(pose[1]), z=float(pose[2]), yaw=float(pose[3]))
                pictures.append(env.render())
                poses.append(pose)
                identities.append({'trial_id': int(task.stem), 'kind': kind, 'index': len(pictures) - 1})
    finally:
        env.close()
    save_frames(output / 'views.npz', np.asarray(pictures))
    save_arrays(output / 'poses.npz', poses=np.asarray(poses))
    write_json(output / 'views.json', {'identities': identities, 'dynamics': msgspec.to_builtins(dynamics)})
