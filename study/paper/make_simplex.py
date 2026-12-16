"""Figure: four ways to optimize a probability vector (Section 3), from data/simplex.json (experiments/simplex.py)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
COLORS = {"sqrt": "#1F5FA8", "eg": "#55A868", "softmax": "#DD8452", "projected": "#8172B3"}
LABELS = {"sqrt": "square root (ours)", "eg": "exponentiated gradient", "softmax": "softmax",
          "projected": "projected"}
CORNERS = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])


def xy(p):
    return np.asarray(p) @ CORNERS


def triangle(ax, scheme, data):
    ax.plot(*np.r_[CORNERS, CORNERS[:1]].T, color="0.55", lw=0.6)
    for path in data["schemes"][scheme]["paths"]:
        pts = xy(path)
        ax.plot(*pts.T, color=COLORS[scheme], lw=1.0)
        ax.plot(*pts[0], "o", color="0.25", ms=2.2)
    ax.plot(*xy(data["target"]), "*", color="k", ms=6, zorder=5)
    ax.set_title(LABELS[scheme], fontsize=6.5, pad=1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.04, 0.9)


def main():
    data = json.loads((ROOT / "data" / "simplex.json").read_text())
    fig = plt.figure(figsize=(5.5, 2.5))
    grid = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1.35, 1.35], height_ratios=[1, 1], wspace=0.45, hspace=0.38,
                            left=0.01, right=0.99, top=0.88, bottom=0.17)
    for i, scheme in enumerate(["sqrt", "eg", "softmax", "projected"]):
        triangle(fig.add_subplot(grid[i // 2, i % 2]), scheme, data["trajectories"])
    fig.text(0.005, 0.965, "a", fontsize=9, fontweight="bold")

    rev = data["revival"]
    eps = np.asarray(rev["epsilons"])
    ax = fig.add_subplot(grid[:, 2])
    for scheme in ["sqrt", "eg", "softmax", "projected"]:
        steps = rev["gd"][scheme]["steps"]
        ok = [i for i, s in enumerate(steps) if s is not None]
        ax.plot(eps[ok], np.asarray(steps, dtype=float)[ok], "-o", color=COLORS[scheme], ms=2.5, lw=1)
        if len(ok) < len(steps):
            ax.annotate("", xy=(eps[ok[-1]] / 6, 6e6), xytext=(eps[ok[-1]], 1.1e6), annotation_clip=False,
                        arrowprops=dict(arrowstyle="->", color=COLORS[scheme], lw=0.8))
            ax.text(eps[ok[-1]] / 25, 1.0e6, "$>10^6$", color=COLORS[scheme], fontsize=6, va="center")
    for scheme in ["sqrt", "softmax"]:
        steps = np.asarray(rev["adam"][scheme]["steps"], dtype=float)
        ax.plot(eps, steps, "--", color=COLORS[scheme], lw=1)
    for scheme in ["sqrt", "softmax"]:
        steps = np.asarray(rev["supervised"][scheme]["steps"], dtype=float)
        ax.plot(eps, steps, ":", color=COLORS[scheme], lw=1.2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_ylim(0.5, 5e8)
    ax.set_xlabel("initial weight $\\rho$", fontsize=7)
    ax.set_ylabel("steps until the weight exceeds 1/4", fontsize=7)
    ax.set_title("reviving a small probability", fontsize=7.5, pad=2)
    ax.plot([], [], "k-", lw=1, label="gradient descent")
    ax.plot([], [], "k--", lw=1, label="Adam")
    ax.plot([], [], "k:", lw=1, label="observed credit")
    ax.legend(fontsize=5.8, frameon=False, loc="upper left", handlelength=1.8)
    ax.tick_params(labelsize=6)
    fig.text(0.47, 0.965, "b", fontsize=9, fontweight="bold")

    cond = data["conditioning"]
    d = np.asarray(cond["deltas"])
    ax = fig.add_subplot(grid[:, 3])
    for scheme in ["sqrt", "eg", "softmax", "projected"]:
        ax.plot(d, cond["schemes"][scheme]["steps"], "-o", color=COLORS[scheme], ms=2.5, lw=1, label=LABELS[scheme])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("smallest optimal weight $\\delta$", fontsize=7)
    ax.set_ylabel("steps to convergence", fontsize=7)
    ax.set_title("one step size for all optima", fontsize=7.5, pad=2)
    ax.set_ylim(2, 4e4)
    ax.legend(fontsize=5.8, frameon=False, loc="upper left")
    ax.tick_params(labelsize=6)
    fig.text(0.735, 0.965, "c", fontsize=9, fontweight="bold")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "simplex.pdf", bbox_inches="tight")
    fig.savefig(OUT / "simplex.png", dpi=220, bbox_inches="tight")
    print(OUT / "simplex.pdf")


if __name__ == "__main__":
    main()
