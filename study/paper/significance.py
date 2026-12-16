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
    three = json.loads((ROOT.parent / "cscg-sgd" / "data" / "warpcraft" / "results.json").read_text())
    final = max(p["phase"] for p in three["paired_navigation"])
    for env in sorted({p["environment"] for p in three["paired_navigation"]}):
        for left, right in (("sgd", "softmax"), ("sgd", "gradcscg")):
            rows = [p for p in three["paired_navigation"] if p["environment"] == env and p["phase"] == final
                    and p["left"] == left and p["right"] == right]
            b = sum(p["left_only_success"] for p in rows)
            c = sum(p["right_only_success"] for p in rows)
            p_value = float(binomtest(b, b + c, 0.5).pvalue) if b + c else None
            result["3d"][f"{env} / {left} vs {right}"] = {"left_only": b, "right_only": c, "p": p_value}
            print(f"{env:18s} {left} vs {right:9s} only left {b:3d} only right {c:3d} McNemar p={p_value:.2g}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "significance.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
