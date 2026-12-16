"""Parameterization x optimizer on the small room (Section 4, Appendix C): table and learning-rate sweeps."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
ORDER = ["sqrt-adam", "softmax-adam", "projected-adam", "sqrt-gd", "softmax-gd", "projected-gd", "eg"]
SCHEME = {"sqrt": "square root (ours)", "softmax": "softmax", "projected": "projected", "eg": "exponentiated gradient"}
OPTIMIZER = {"adam": "Adam", "gd": "gradient descent"}
COLORS = {"sqrt": "#1F5FA8", "eg": "#55A868", "softmax": "#DD8452", "projected": "#8172B3"}


def split(method):
    return ("eg", "gd") if method == "eg" else tuple(method.rsplit("-", 1))


def summarize(runs, method, lr):
    rs = [r for r in runs if r["method"] == method and r["lr"] == lr]
    finite = [r for r in rs if r["finite"]]
    if len(finite) < len(rs):
        return {"n": len(rs), "finite": len(finite)}
    test = [r["test_bps"] for r in finite]
    succ = [r["successor_accuracy"] for r in finite]
    return {"n": len(rs), "finite": len(finite), "test_mean": float(np.mean(test)), "test_max": float(np.max(test)),
            "validation_mean": float(np.mean([r["validation_bps"] for r in finite])),
            "successor_mean": float(np.mean(succ)), "exact": int(sum(s == 1.0 for s in succ)),
            "active_mean": float(np.mean([r["active_clones"] for r in finite])),
            "fit_s_median": float(np.median([r["fit_s"] for r in finite]))}


def main():
    data = json.loads((ROOT / "data" / "small_room.json").read_text())
    runs, grids, selected = data["runs"], data["grids"], data["selected_lr"]
    floor = data["floor_bps"]["test"]
    numbers = {"floor_bps": data["floor_bps"], "selected": {}, "sweeps": {}}
    lines = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
             r"& & selected & test NLL & recovered & exact & active \\",
             r"Coordinates & Optimizer & rate & (bits/obs.)$\downarrow$ & transitions$\uparrow$ & (of 5)$\uparrow$ & clones \\", r"\midrule"]
    for i, method in enumerate(ORDER):
        scheme, opt = split(method)
        row = summarize(runs, method, selected[method])
        numbers["selected"][method] = {"lr": selected[method], **row}
        numbers["sweeps"][method] = {str(lr): summarize(runs, method, lr) for lr in grids[method]}
        if method == "sqrt-gd":
            lines.append(r"\addlinespace")
        lines.append(f"{SCHEME[scheme]} & {OPTIMIZER[opt] if method != 'eg' else 'multiplicative'} & {selected[method]:g} & "
                     f"{row['test_mean']:.4f} & {100 * row['successor_mean']:.2f}\\% & {row['exact']} & "
                     f"{row['active_mean']:.0f} \\\\")
    lines += [r"\addlinespace", f"true model (floor) & & & {floor:.4f} & 100\\% & & 80 \\\\", r"\bottomrule",
              r"\end{tabular}"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "small_room_table.tex").write_text("\n".join(lines) + "\n")
    (OUT / "small_room_numbers.json").write_text(json.dumps(numbers, indent=1) + "\n")

    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.9), gridspec_kw=dict(wspace=0.45))
    for ax, metric, ylabel in ((axes[0], "test_mean", "test NLL (bits/observation)$\\downarrow$"),
                               (axes[1], "successor_mean", "recovered transitions$\\uparrow$"),
                               (axes[2], "active_mean", "active clones")):
        for method in ORDER:
            scheme, opt = split(method)
            sweep = numbers["sweeps"][method]
            lrs = [float(k) for k, v in sweep.items() if metric in v]
            vals = [sweep[k][metric] for k, v in sweep.items() if metric in v]
            x = np.asarray(lrs) / selected[method]
            ax.plot(x, vals, "-o" if opt == "adam" else "--s", color=COLORS[scheme], ms=2.5, lw=1,
                    label=f"{SCHEME[scheme]}, {OPTIMIZER[opt] if method != 'eg' else 'multiplicative'}")
        ax.set_xscale("log")
        ax.set_xlabel("rate / selected rate")
        ax.set_ylabel(ylabel)
        if metric == "test_mean":
            ax.set_yscale("log")
            ax.axhline(floor, color="0.5", lw=0.6, ls=":")
        if metric == "active_mean":
            ax.axhline(80, color="0.5", lw=0.6, ls=":")
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=5.8, frameon=False, ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, 0.92))
    fig.savefig(OUT / "small_room_sweep.pdf", bbox_inches="tight")
    fig.savefig(OUT / "small_room_sweep.png", dpi=200, bbox_inches="tight")
    for method in ORDER:
        r = numbers["selected"][method]
        print(f"{method:15s} lr={r['lr']:<7g} test {r['test_mean']:.4f} succ {r['successor_mean']:.3f} "
              f"exact {r['exact']} active {r['active_mean']:.0f}")
    print("floor", data["floor_bps"])


if __name__ == "__main__":
    main()
