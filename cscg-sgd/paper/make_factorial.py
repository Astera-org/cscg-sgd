"""Plot the effects of transition coordinates and initialization on the empty-room task."""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
sys.path.insert(0, str(Path(__file__).parent))
from make_toy import METHODS, load_runs, nll

FLOOR = 5e-5


def cell(rows, method, tau):
    rs = [r for r in rows if r["task"] == "empty_room" and r["method"] == method and float(r["config"]["init_tau"]) == tau]
    rs.sort(key=lambda r: r["seed"])
    vals = [nll(r) for r in rs]
    successor = [float(r["metrics"]["successor_accuracy"]) for r in rs]
    summary = dict(n=len(rs), median=st.median(vals), max=max(vals), at_floor=sum(v < FLOOR for v in vals),
                   exact=sum(s == 1.0 for s in successor), successor_min=min(successor),
                   successor_mean=st.mean(successor)) if rs else None
    return vals, summary


def draw_factorial(ax, rows, summary):
    """Compare the square-root and softmax models across initial concentrations and training walks."""
    taus = (2.5, 20.0, 100.0)
    rows_drawn = []
    for coords in ("square", "softmax"):
        for i, tau in enumerate(taus):
            method = {("square", True): "sgd", ("square", False): "sgd-init",
                      ("softmax", True): "softmax-ours", ("softmax", False): "softmax-ours-init"}[coords, tau == 2.5]
            vals, s = cell(rows, method, tau)
            summary["factorial"][f"{coords} tau={tau:g}"] = s
            rows_drawn.append((3 * i + (0 if coords == "square" else 1), "sgd" if coords == "square" else "softmax-ours", vals))
    vals, s = cell(rows, "softmax", 100.0)
    summary["factorial"]["softmax best recipe tau=100"] = s
    rows_drawn.append((9.4, "softmax", vals))
    for y, key, vals in rows_drawn:
        color = METHODS[key][1]
        ax.boxplot(vals, positions=[y], vert=False, widths=.7, showfliers=False, patch_artist=True,
                   medianprops=dict(color=color, lw=1.1), boxprops=dict(facecolor=(*to_rgb(color), .25),
                   edgecolor=color, lw=.6), whiskerprops=dict(color=color, lw=.6), capprops=dict(color=color, lw=.6))
        ax.scatter(vals, y + np.linspace(-.22, .22, len(vals)), s=2.5, color=color, lw=0, zorder=3)
    ax.text(1.5e-4, 0, "ours", color=METHODS["sgd"][1], fontsize=6, va="center", ha="left")
    ax.text(3e-2, 1, "ours with softmax", color=METHODS["softmax-ours"][1], fontsize=6, va="center", ha="right")
    ax.axhline(8.45, color="0.8", lw=0.6)
    ax.axvline(2e-5, color="0.55", lw=0.6, ls=":", zorder=0)
    ax.set_xscale("log")
    ax.set_xlim(8e-6, .6)
    ax.set_xticks([1e-5, 1e-3, 1e-1])
    ax.set_ylim(9.9, -.6)
    ax.set_yticks([.5, 3.5, 6.5, 9.4], ["$\\tau$ = 2.5", "$\\tau$ = 20", "$\\tau$ = 100", "softmax,\nretuned"], fontsize=6)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.set_xlabel(r"test NLL (bits/obs) $\downarrow$", fontsize=7, labelpad=1)


def main():
    rows = [r for r in load_runs() if r["walk"] == "independent"]
    summary = {"factorial": {}}
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(3.0, 1.35))
    draw_factorial(ax, rows, summary)
    ax.tick_params(labelsize=6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.savefig(OUT / "factorial.pdf", bbox_inches="tight")
    fig.savefig(OUT / "factorial.png", dpi=200, bbox_inches="tight")
    (OUT / "factorial_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
