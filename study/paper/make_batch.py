"""Table: minibatch size on the small room, from data/batch_size.json (experiments/batch_size.py) and data/small_room.json (batch 64)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
NAMES = {"sqrt-adam": "square root (ours)", "softmax-adam": "softmax"}


def summary(rs):
    s = np.array([r["successor_accuracy"] for r in rs])
    return {"n": len(rs), "test_bps": float(np.mean([r["test_bps"] for r in rs])), "successor_mean": float(s.mean()),
            "successor_min": float(s.min()), "successor_max": float(s.max()), "exact": int((s == 1.0).sum()),
            "active": float(np.mean([r["active_clones"] for r in rs]))}


def selected_runs(data, method, batch_key=None):
    """Runs at a method's selected rate; batch_key picks the per-batch selection of batch_size.py's files."""
    lr = data["selected_lr"][batch_key][method] if batch_key else data["selected_lr"][method]
    return [r for r in data["runs"] if r["method"] == method and r["lr"] == lr and r["finite"]
            and (batch_key is None or r["batch"] == int(batch_key))], lr


def main():
    small = json.loads((ROOT / "data" / "small_room.json").read_text())
    eps_study = json.loads((ROOT / "data" / "adam_eps.json").read_text())
    batch8 = json.loads((ROOT / "data" / "batch_size.json").read_text())
    batch0 = json.loads((ROOT / "data" / "batch_size_eps0.json").read_text())
    numbers = {}
    lines = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
             r"Chunks & Coordinates & rate & test NLL & recovered & exact \\",
             r"per update & & & (bits/obs.)$\downarrow$ & transitions$\uparrow$ & (of 5)$\uparrow$ \\", r"\midrule"]
    for eps, data, title in ((1e-8, batch8, "Adam's $\\epsilon=10^{-8}$ (Table~\\ref{tab:small-room})"),
                             (1e-300, batch0, "Adam's $\\epsilon=10^{-300}$, effectively zero")):
        lines.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\")
        for size in [small["batch"]] + data["batches"]:
            for method in data["methods"]:
                if size == small["batch"] and eps == 1e-8:
                    rs, lr = selected_runs(small, method)
                elif size == small["batch"]:
                    lr = eps_study["selected_lr"][method][str(eps)]
                    rs = [r for r in eps_study["runs"] if r["method"] == method and r["eps"] == eps and r["lr"] == lr and r["finite"]]
                else:
                    rs, lr = selected_runs(data, method, str(size))
                row = summary(rs) | {"lr": lr}
                numbers[f"{eps:g}/{size}/{method}"] = row
                lines.append(f"{size if method == data['methods'][0] else ''} & {NAMES[method]} & {lr:g} & {row['test_bps']:.4f} & "
                             f"{100 * row['successor_mean']:.1f}\\% & {row['exact']} \\\\")
        lines.append(r"\addlinespace")
    lines = lines[:-1] + [r"\bottomrule", r"\end{tabular}"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "batch_table.tex").write_text("\n".join(lines) + "\n")
    (OUT / "batch_numbers.json").write_text(json.dumps(numbers, indent=1) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
