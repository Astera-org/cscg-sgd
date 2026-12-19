"""Summarize WarpCraft scores across environments, seeds, phases and methods."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

ENVIRONMENTS = ('hard_square_10x10', 't_maze')
SEEDS = tuple(range(10))
METHODS = {'sgd': 'Ours', 'softmax': 'Ours with softmax coordinates', 'gradcscg': 'gradCSCG'}


def score(path):
    with np.load(path) as data:
        value = float(data['nll_bps'])
        return {'nll_bps': value if np.isfinite(value) else None, 'finite': bool(np.isfinite(value)),
                'walks': len(data['lengths']), 'observations': int(data['lengths'].sum())}


def endpoint(folder):
    summary = json.loads((folder / 'summary.json').read_text())
    trials = sorted(summary['results'], key=lambda t: t['trial_id'])
    assert [t['trial_id'] for t in trials] == list(range(50)), folder
    with np.load(folder / 'graph_nodes.npz') as graph:
        weight = graph['occupancy']
        trace = np.trace(graph['covariance_xy'], axis1=1, axis2=2)
        mask = np.isfinite(trace) & (weight > 0)
        spatial_rms = float(np.sqrt(np.average(np.maximum(trace[mask], 0), weights=weight[mask])))
        active = int(graph['active'].sum())
    successes = sum(t['success'] for t in trials)
    row = {'trials': len(trials), 'successes': successes, 'success_rate': successes / len(trials),
           'reached': sum(t['reached'] for t in trials),
           'successful_stops': sum(t['stopped'] and t['success'] for t in trials),
           'stopped_outside_goal': sum(t['stopped'] and not t['success'] for t in trials),
           'left_goal_region': sum(t['reached'] and not t['success'] for t in trials),
           'mean_position_error_m': float(np.mean([t['position_error_m'] for t in trials])),
           'mean_actions': float(np.mean([t['n_actions'] for t in trials])),
           'mean_path_length_m': float(np.mean([t['path_length_m'] for t in trials])),
           'active_states': active, 'occupancy_weighted_spatial_rms_m': spatial_rms,
           'scores': {split: score(folder / f'{split}_score.npz') for split in ('validation', 'test')}}
    return row, trials


def paired(a, b):
    assert [t['goal_id'] for t in a] == [t['goal_id'] for t in b]
    pairs = list(zip((t['success'] for t in a), (t['success'] for t in b), strict=True))
    return {'both_success': sum(x and y for x, y in pairs), 'left_only_success': sum(x and not y for x, y in pairs),
            'right_only_success': sum(y and not x for x, y in pairs),
            'both_failure': sum(not x and not y for x, y in pairs)}


def analyze(root):
    root = Path(root)
    fits, rows, records, comparisons = [], [], [], []
    for env, seed in itertools.product(ENVIRONMENTS, SEEDS):
        trials = {}
        for method in METHODS:
            fit = f'{env}-s{seed}-{method}'
            phases = []
            for phase in (0, 1):
                settings = json.loads((root / 'fits' / fit / f'phase_{phase}.json').read_text())
                settings.pop('n_clones', None)
                phases.append({'phase': phase, 'settings': settings})
                row, trials[method, phase] = endpoint(root / 'evaluation' / f'{fit}-phase{phase}')
                rows.append({'environment': env, 'seed': seed, 'method': method, 'phase': phase, 'fit': fit} | row)
                records.append({'environment': env, 'seed': seed, 'method': method, 'phase': phase,
                                'results': trials[method, phase]})
            fits.append({'environment': env, 'seed': seed, 'method': method, 'fit': fit, 'phases': phases})
        for phase in (0, 1):
            for left, right in itertools.combinations(METHODS, 2):
                comparisons.append({'environment': env, 'seed': seed, 'phase': phase, 'left': left, 'right': right,
                                    **paired(trials[left, phase], trials[right, phase])})
    report = {'methods': METHODS, 'fits': fits, 'rows': rows, 'paired_navigation': comparisons,
              'trial_records': records}
    (root / 'results.json').write_text(json.dumps(report, indent=1, allow_nan=False) + '\n')
    for r in rows:
        if r['phase'] == 1:
            print(f"{r['environment']:18s} s{r['seed']} {r['method']:8s} {r['successes']:2d}/50 "
                  f"test NLL {r['scores']['test']['nll_bps']:.3f} RMS {r['occupancy_weighted_spatial_rms_m']:.2f} m")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, required=True)
    analyze(parser.parse_args().root)


if __name__ == '__main__':
    main()
