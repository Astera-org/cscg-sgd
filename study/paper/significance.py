"""Compute paired comparisons across seeds and navigation trials."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
sys.path.insert(0, str(ROOT.parent / "cscg-sgd" / "paper"))
import make_toy as room_plots

ARM = {"tau": "EM", "recipe": "gradCSCG", "recipe-square-x1": "gradCSCG, our coordinates",
       "softmax-ours": "ours, softmax coordinates", "softmax": "ours, softmax retuned", "sgd": "ours",
       "sgd+shrink": "ours + consolidation"}


def sign_test(better, worse):
    n = better + worse
    return {"better": better, "worse": worse, "ties": None,
            "p": float(binomtest(better, n, 0.5).pvalue) if n else None}


def main():
    result = {"rooms": {}, "3d": {}}
    per_walk = {}
    for r in room_plots.load_runs():
        if r["walk"] == "independent" and r["method"] in ARM:
            per_walk.setdefault(r["task"], {}).setdefault(ARM[r["method"]], {})[r["seed"]] = r["metrics"]
    for room, arms in per_walk.items():
        ours = arms["ours + consolidation"] if "ours + consolidation" in arms else arms["ours"]
        result["rooms"][room] = {}
        for other, metrics in arms.items():
            if other in ("ours", "ours + consolidation"):
                continue
            for key in ("successor_accuracy", "navigation_success"):
                base = arms["ours"] if key == "successor_accuracy" else ours
                pairs = [(base[w][key], metrics[w][key]) for w in sorted(set(base) & set(metrics))]
                better = sum(a > b for a, b in pairs)
                worse = sum(a < b for a, b in pairs)
                entry = sign_test(better, worse) | {"ties": len(pairs) - better - worse, "walks": len(pairs)}
                result["rooms"][room][f"{other} / {key}"] = entry
                print(f"{room:11s} ours vs {other:28s} {key:18s} better {better:2d} worse {worse:2d} ties {entry['ties']} p={entry['p']}")
    readout = json.loads((ROOT.parent / "cscg-sgd" / "data" / "warpcraft" / "results.json").read_text())
    final = max(r["phase"] for r in readout["rows"])
    for env in sorted({r["environment"] for r in readout["rows"]}):
        successes = {}
        for r in readout["rows"]:
            if r["environment"] == env and r["phase"] == final:
                successes.setdefault(r["method"], {})[r["seed"]] = r["successes"]
        for left, right in (("sgd", "softmax"), ("sgd", "gradcscg")):
            seeds = sorted(set(successes[left]) & set(successes[right]))
            diffs = [successes[left][s] - successes[right][s] for s in seeds]
            better, worse = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
            entry = sign_test(better, worse) | {"ties": len(diffs) - better - worse, "seeds": len(diffs)}
            result["3d"][f"{env} / {left} vs {right}"] = entry
            print(f"{env:18s} {left} vs {right:9s} seeds better {better:2d} worse {worse:2d} ties {entry['ties']} p={entry['p']}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "significance.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
