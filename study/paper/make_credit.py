"""Plot posterior credit as a function of transition probability."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
COLORS = {"sqrt": "#1F5FA8", "softmax": "#DD8452"}
SHOW = [("sqrt-adam", "0", "all", "0.3", "-o", "initialization, all entries"),
        ("sqrt-adam", "0", "final_argmax", "0.3", ":^", "initialization, square root's winners"),
        ("softmax-adam", "0", "final_argmax", "0.55", ":v", "initialization, softmax's winners"),
        ("sqrt-adam", "100", "all", "#1F5FA8", "-o", "square root, 100 updates"),
        ("sqrt-adam", "100", "final_argmax", "#1F5FA8", ":^", "square root, 100 updates, winners"),
        ("softmax-adam", "100", "all", "#DD8452", "-o", "softmax, 100 updates"),
        ("softmax-adam", "100", "final_argmax", "#DD8452", ":^", "softmax, 100 updates, winners")]


def pooled(runs, method, checkpoint, subset="all"):
    """Median over walks of each bin's median log10 xi and log10 r, with the bins' total counts."""
    tables = [r["checkpoints"][checkpoint][subset]["bins"] for r in runs if r["method"] == method and checkpoint in r["checkpoints"]]
    centers = sorted({b["log10_p_center"] for t in tables for b in t})
    rows = []
    for c in centers:
        found = [b for t in tables for b in t if b["log10_p_center"] == c]
        count = sum(b["count"] for b in found)
        if count < (50 if subset == "all" else 10):
            continue
        rows.append({"center": c, "count": count,
                     "xi": float(np.median([b["log10_xi"][1] for b in found])),
                     "xi_lo": float(np.median([b["log10_xi"][0] for b in found])),
                     "xi_hi": float(np.median([b["log10_xi"][2] for b in found])),
                     "r": float(np.median([b["log10_r"][1] for b in found])),
                     "r_lo": float(np.median([b["log10_r"][0] for b in found])),
                     "r_hi": float(np.median([b["log10_r"][2] for b in found]))})
    return rows


def main():
    data = json.loads((ROOT / "data" / "credit_scaling.json").read_text())
    runs = data["runs"]
    numbers = {"slopes": {}}
    for method in data["methods"]:
        for c in data["checkpoints"]:
            for subset in ("all", "final_argmax"):
                slopes = [r["checkpoints"][str(c)][subset]["slope"] for r in runs if r["method"] == method and str(c) in r["checkpoints"]]
                slopes = [s for s in slopes if s is not None]
                if slopes:
                    numbers["slopes"][f"{method}/{c}/{subset}"] = {"mean": float(np.mean(slopes)), "min": float(min(slopes)), "max": float(max(slopes))}
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.1), gridspec_kw=dict(wspace=0.35))
    for method, checkpoint, subset, color, style, label in SHOW:
        rows = pooled(runs, method, checkpoint, subset)
        x = [r["center"] for r in rows]
        if subset == "all":
            axes[0].fill_between(x, [r["xi_lo"] for r in rows], [r["xi_hi"] for r in rows], color=color, alpha=0.12, lw=0)
        axes[0].plot(x, [r["xi"] for r in rows], style, color=color, ms=3 if subset != "all" else 2.5, lw=1, label=label)
        axes[1].plot(x, [r["r"] for r in rows], style, color=color, ms=3 if subset != "all" else 2.5, lw=1)
    rows0 = pooled(runs, "sqrt-adam", "0")
    offset = np.median([r["xi"] - r["center"] for r in rows0])
    x = np.array([-30.0, 0.0])
    axes[0].plot(x, x + offset, ":", color="0.4", lw=0.8)
    axes[0].text(-9, -9 + offset - 6, "slope 1", fontsize=6, color="0.4", rotation=38)
    axes[0].set_xlim(-30.5, 0.5)
    axes[0].set_ylim(-32, 3)
    axes[0].set_xlabel("$\\log_{10}$ probability $p_k$")
    axes[0].set_ylabel("$\\log_{10}$ expected count $\\xi_k$")
    axes[0].set_title("credit against probability", fontsize=7.5, pad=2)
    axes[1].set_xlim(-30.5, 0.5)
    axes[1].set_xlabel("$\\log_{10}$ probability $p_k$")
    axes[1].set_ylabel("$\\log_{10}$ sensitivity $\\xi_k/p_k$")
    axes[1].set_title("credit per unit probability", fontsize=7.5, pad=2)
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=5.5, frameon=False, loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, -0.08), handlelength=1.8, columnspacing=1.2)
    for ax, letter in zip(axes, "ab"):
        ax.text(-0.22, 1.06, letter, transform=ax.transAxes, fontsize=9, fontweight="bold")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "credit.pdf", bbox_inches="tight")
    fig.savefig(OUT / "credit.png", dpi=220, bbox_inches="tight")
    (OUT / "credit_numbers.json").write_text(json.dumps(numbers, indent=1) + "\n")
    for k, v in numbers["slopes"].items():
        print(f"slope {k}: {v['mean']:.2f} [{v['min']:.2f}, {v['max']:.2f}]")


if __name__ == "__main__":
    main()
