"""The aliased rooms: the two rooms of the toy experiments (figures/rooms.pdf) and the small room of Appendix C (figures/small_room_layout.pdf)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrow, Rectangle

ROOT = Path(__file__).resolve().parents[1]
from cogmap_repro.rooms import EMPTY_ROOM_OBSERVATIONS, ROOM_OBSERVATIONS

OUT = ROOT / "paper" / "figures"
FOUR = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
EMPTY = {k: tuple(0.45 * c + 0.55 for c in plt.get_cmap("Set1")(k)[:3]) for k in range(9)}


def draw(ax, grid, colors, title, labels):
    h, w = grid.shape
    for r in range(h):
        for c in range(w):
            ax.add_patch(Rectangle((c, h - 1 - r), 1, 1, facecolor=colors[int(grid[r, c])], edgecolor="white", lw=1.2))
            if labels:
                ax.text(c + 0.5, h - 0.5 - r, str(int(grid[r, c])), ha="center", va="center", fontsize=6.5, color="0.25")
    ax.set_xlim(-0.05, w + 0.05)
    ax.set_ylim(-0.05, h + 0.05)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=8.5, pad=3)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(5.4, 1.65), gridspec_kw=dict(width_ratios=[1, 1, 0.62], wspace=0.08))
    draw(axes[0], ROOM_OBSERVATIONS, FOUR, "Four-color room (4 symbols)", False)
    draw(axes[1], EMPTY_ROOM_OBSERVATIONS, EMPTY, "Empty room (9 symbols)", True)
    ax = axes[2]
    ax.add_patch(Rectangle((0.5, 0.75), 1, 1, facecolor="#E8E8E8", edgecolor="0.6", lw=0.8))
    ax.add_patch(Rectangle((0.5, 1.75), 1, 1, facecolor="#E8E8E8", edgecolor="0.6", lw=0.8, ls="--"))
    ax.add_patch(FancyArrow(1.0, 1.05, 0, 0.45, width=0.07, head_width=0.24, head_length=0.18, color="k"))
    ax.annotate("", xy=(1.0, 2.25), xytext=(1.0, 1.62), arrowprops=dict(arrowstyle="->", lw=0.9, color="#C44E52"))
    ax.text(1.12, 1.95, "forward", fontsize=6.5, color="#C44E52", va="center")
    ax.annotate("", xy=(0.45, 1.3), xytext=(0.82, 1.62), arrowprops=dict(arrowstyle="->", lw=0.9, color="#4C72B0",
                                                                         connectionstyle="arc3,rad=0.4"))
    ax.text(0.02, 1.05, "left", fontsize=6.5, color="#4C72B0")
    ax.annotate("", xy=(1.55, 1.3), xytext=(1.18, 1.62), arrowprops=dict(arrowstyle="->", lw=0.9, color="#4C72B0",
                                                                         connectionstyle="arc3,rad=-0.4"))
    ax.text(1.55, 1.05, "right", fontsize=6.5, color="#4C72B0")
    ax.text(1.0, 0.45, "pose = cell + heading\n48 cells × 4 = 192 states", ha="center", va="top", fontsize=6.5)
    ax.set_xlim(0, 2.1)
    ax.set_ylim(-0.1, 3.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Egocentric agent", fontsize=8.5, pad=3)
    fig.savefig(OUT / "rooms.pdf", bbox_inches="tight")
    fig.savefig(OUT / "rooms.png", dpi=200, bbox_inches="tight")
    print(OUT / "rooms.pdf")

    room = np.asarray(json.loads((ROOT / "data" / "small_room.json").read_text())["room"])
    fig, ax = plt.subplots(figsize=(1.9, 1.65))
    draw(ax, room, EMPTY, "Small room (9 symbols)", True)
    fig.savefig(OUT / "small_room_layout.pdf", bbox_inches="tight")
    fig.savefig(OUT / "small_room_layout.png", dpi=200, bbox_inches="tight")
    print(OUT / "small_room_layout.pdf")


if __name__ == "__main__":
    main()
