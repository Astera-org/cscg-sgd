"""Run the WarpCraft study on four GPUs, then write ROOT/results.json."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue

from .analysis import ENVIRONMENTS, METHODS, SEEDS, analyze

# Every study process: float32 matmuls at full precision, no JAX preallocation, EGL rendering.
RUNTIME = {'JAX_DEFAULT_MATMUL_PRECISION': 'highest', 'XLA_PYTHON_CLIENT_PREALLOCATE': 'false',
           'OMP_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'MUJOCO_GL': 'egl'}


def run(root, name, args, gpus):
    """Run one stage on ``gpus``, logging to ROOT/logs/<name>.log."""
    (root / 'logs').mkdir(parents=True, exist_ok=True)
    with (root / 'logs' / f'{name}.log').open('a') as log:
        print(name, 'on GPUs', gpus, flush=True)
        code = subprocess.run([sys.executable, '-u', '-m', 'experiments.warpcraft.stage', *map(str, args)],
                              stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                              env=os.environ | RUNTIME | {'CUDA_VISIBLE_DEVICES': gpus}).returncode
    if code:
        raise RuntimeError(f'{name} failed ({code}); see {root}/logs/{name}.log')


def pool(root, jobs, lanes):
    """Run (name, args, output) jobs on single-GPU lanes, skipping those whose output exists."""
    pending = Queue()
    for job in jobs:
        if not job[2].exists():
            pending.put(job)

    def lane(gpu):
        while True:
            try:
                name, args, _ = pending.get_nowait()
            except Empty:
                return
            run(root, name, args, gpu)

    with ThreadPoolExecutor(max_workers=len(lanes)) as executor:
        list(executor.map(lane, lanes))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, required=True)
    root = parser.parse_args().root.resolve()
    from .dependencies import require_warpcraft, visual_adapter
    require_warpcraft()
    visual_adapter()
    import jax
    try:
        devices = jax.devices("gpu")
    except RuntimeError:
        devices = []
    if len(devices) < 4:
        raise SystemExit("The full WarpCraft study requires four visible NVIDIA GPUs and a CUDA-enabled JAX installation.")
    gpus = '0,1,2,3'
    cases = [(env, seed, f'{env}-s{seed}') for env in ENVIRONMENTS for seed in SEEDS]
    for env, seed, tag in cases:
        dataset, perception, views = (root / kind / tag for kind in ('datasets', 'perception', 'views'))
        if not (dataset / 'configuration.json').exists():
            run(root, f'{tag}-collect', ['collect', '--out', dataset, '--env', env, '--seed', seed], gpus)
        if not (perception / 'configuration.json').exists():
            run(root, f'{tag}-perception', ['perception', '--dataset', dataset, '--out', perception], gpus)
        if not (views / 'views.json').exists():
            run(root, f'{tag}-views', ['views', '--dataset', dataset, '--out', views], '0')
        for method in ('sgd', 'softmax'):
            fit = root / 'fits' / f'{tag}-{method}'
            if not (fit / 'training.json').exists():
                run(root, fit.name, ['fit', '--method', method, '--dataset', dataset, '--perception', perception,
                                     '--out', fit], gpus)
    inputs = {tag: ['--dataset', root / 'datasets' / tag, '--perception', root / 'perception' / tag]
              for _, _, tag in cases}
    gradcscg = [(f'{tag}-gradcscg', ['fit', '--method', 'gradcscg', *inputs[tag], '--out', root / 'fits' / f'{tag}-gradcscg'],
                 root / 'fits' / f'{tag}-gradcscg' / 'training.json') for _, _, tag in cases]
    pool(root, gradcscg, ['0', '1'])
    evaluations = []
    for _, _, tag in cases:
        for method in METHODS:
            for phase in (0, 1):
                fit, output = root / 'fits' / f'{tag}-{method}', root / 'evaluation' / f'{tag}-{method}-phase{phase}'
                evaluations.append((output.name, ['evaluate', '--method', method, '--phase', phase, *inputs[tag],
                                                  '--fit', fit, '--out', output], output / 'summary.json'))
    pool(root, evaluations, gpus.split(','))
    analyze(root)


if __name__ == '__main__':
    main()
