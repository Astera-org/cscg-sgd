"""One stage of the study in its own process (run_study.py runs them in order)."""
from __future__ import annotations

import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['collect', 'perception', 'views', 'fit', 'evaluate'])
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--dataset', type=Path)
    p.add_argument('--perception', type=Path)
    p.add_argument('--fit', type=Path)
    p.add_argument('--method', choices=['sgd', 'softmax', 'gradcscg'])
    p.add_argument('--phase', type=int)
    p.add_argument('--env')
    p.add_argument('--seed', type=int)
    a = p.parse_args()
    if a.stage in ('collect', 'views', 'evaluate'):
        from .dependencies import require_warpcraft
        require_warpcraft()
    if a.stage == 'collect':
        from .data import collect
        collect(a.out, a.env, a.seed)
    elif a.stage == 'perception':
        from .dependencies import visual_adapter
        visual_adapter().perceive(a.dataset, a.out)
    elif a.stage == 'views':
        from .views import capture_views
        capture_views(a.dataset, a.out)
    elif a.stage == 'fit' and a.method == 'gradcscg':
        from .fit_gradcscg import fit
        fit(a.dataset, a.perception, a.out)
    elif a.stage == 'fit':
        from .fit_sgd import fit
        fit(a.dataset, a.perception, a.out, a.method)
    else:
        from .evaluate import evaluate
        evaluate(a.dataset, a.perception, a.fit, a.phase, a.method, a.out)


if __name__ == '__main__':
    main()
