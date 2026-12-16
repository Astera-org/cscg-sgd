"""Table: Adam's epsilon in the empty room, from data/empty_room_eps.json (experiments/empty_room_eps.py and collect_empty_room_eps.py)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"


def fmt_nll(x):
    if x >= 1e-3:
        return f"{x:.3g}"
    exponent = int(np.floor(np.log10(x)))
    return f"${x / 10 ** exponent:.1f}\\times10^{{{exponent}}}$"


def main():
    data = json.loads((ROOT / "data" / "empty_room_eps.json").read_text())
    rows = data["runs"] + data["baselines"]
    numbers = {}
    lines = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
             r"Coordinates & Adam's $\epsilon$ & recovered & exact$\uparrow$ & held-out NLL & navigation$\uparrow$ & active \\",
             r"& & transitions$\uparrow$ & & median (bits)$\downarrow$ & & clones \\", r"\midrule"]
    for coords, name in (("softmax", "ours, softmax coordinates"), ("square", "ours")):
        for eps in sorted({r["adam_eps"] for r in rows if r["coordinates"] == coords}, reverse=True):
            rs = [r for r in rows if r["coordinates"] == coords and r["adam_eps"] == eps]
            walks = sorted(r["walk"] for r in rs)
            rec = {"n": len(rs), "walks": walks,
                   "successor_mean": float(np.mean([r["successor_accuracy"] for r in rs])),
                   "exact": int(sum(r["successor_accuracy"] >= 1.0 for r in rs)),
                   "nll_median": float(np.median([r["test_nll_bps"] for r in rs])),
                   "navigation": float(np.mean([r["navigation_success"] for r in rs])),
                   "active": float(np.mean([r["active_states"] for r in rs]))}
            numbers[f"{coords}/{eps:g}"] = rec
            label = f"{name} (Table~\\ref{{tab:rooms}})" if eps == 1e-8 else name
            lines.append(f"{label} & $10^{{{int(round(np.log10(eps)))}}}$ & {100 * rec['successor_mean']:.1f}\\% & "
                         f"{rec['exact']}/{rec['n']} & {fmt_nll(rec['nll_median'])} & {100 * rec['navigation']:.1f}\\% & "
                         f"{rec['active']:.0f} \\\\")
        lines.append(r"\addlinespace")
    lines = lines[:-1] + [r"\bottomrule", r"\end{tabular}"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "empty_room_eps_table.tex").write_text("\n".join(lines) + "\n")
    (OUT / "empty_room_eps_numbers.json").write_text(json.dumps(numbers, indent=1) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
