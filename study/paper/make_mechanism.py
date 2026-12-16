"""Draw the small-room epsilon, labeling and commitment figures."""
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
STYLE = {"adam": "-o", "gd": "--s"}
LABEL = {"sqrt": "square root (ours)", "softmax": "softmax"}
OPT = {"adam": "Adam", "gd": "gradient descent"}
SHORT = {"sqrt": "square root", "softmax": "softmax"}
SHORT_OPT = {"adam": "Adam", "gd": "GD"}


def load(name):
    return json.loads((ROOT / "data" / name).read_text())


def split(method):
    return tuple(method.rsplit("-", 1))


def summary(values):
    values = np.asarray(values, dtype=float)
    return {"mean": float(values.mean()), "min": float(values.min()), "max": float(values.max()), "n": int(len(values))}


def band(ax, x, rows, color, style, label=None):
    """Mean with the min-max range over seeds."""
    mean = [r["mean"] for r in rows]
    ax.fill_between(x, [r["min"] for r in rows], [r["max"] for r in rows], color=color, alpha=0.15, lw=0)
    ax.plot(x, mean, style, color=color, ms=2.5, lw=1, label=label)


def main():
    eps, lat, com = load("adam_eps.json"), load("latent_credit.json"), load("commitment.json")
    numbers = {"epsilon": {}, "labels": {}, "commitment": {}}
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False})
    fig, main_axes = plt.subplots(1, 2, figsize=(5.5, 1.8), gridspec_kw=dict(wspace=0.32))
    fig_c, extra_axes = plt.subplots(1, 2, figsize=(5.5, 2.0), gridspec_kw=dict(wspace=0.32))
    axes = list(main_axes) + list(extra_axes)

    ax = axes[0]
    all_eps = sorted({e for m in eps["methods"] for e in eps["epsilons"][m]}, reverse=True)
    position = {e: i for i, e in enumerate(all_eps)}
    for method in eps["methods"]:
        scheme, opt = split(method)
        rows = []
        for e in eps["epsilons"][method]:
            lr = eps["selected_lr"][method][str(e)]
            rs = [r for r in eps["runs"] if r["method"] == method and r["eps"] == e and r["lr"] == lr and r["finite"]]
            rows.append(summary([r["successor_accuracy"] for r in rs]) | {"lr": lr,
                        "test_bps": float(np.mean([r["test_bps"] for r in rs]))})
        numbers["epsilon"][method] = {str(e): row for e, row in zip(eps["epsilons"][method], rows)}
        band(ax, [position[e] for e in eps["epsilons"][method]], rows, COLORS[scheme], STYLE[opt])
    ax.set_xticks(range(len(all_eps)))
    ax.set_xticklabels([f"$10^{{{int(round(np.log10(e)))}}}$" for e in all_eps], fontsize=6)
    ax.set_xlabel("Adam's $\\epsilon$ (not to scale)")
    ax.set_ylabel("recovered transitions$\\uparrow$")
    ax.set_title("smaller $\\epsilon$", fontsize=7.5, pad=2)

    ax = axes[1]
    fractions = lat["label_fractions"]
    positions = [fractions[1] / 4 if f == 0 else f for f in fractions]
    for method in lat["methods"]:
        scheme, opt = split(method)
        rows = []
        for f in fractions:
            rs = [r for r in lat["runs"] if r["method"] == method and r["label_fraction"] == f and r["finite"]]
            rows.append(summary([r["successor_accuracy"] for r in rs]))
        numbers["labels"][method] = {str(f): row for f, row in zip(fractions, rows)}
        band(ax, positions, rows, COLORS[scheme], STYLE[opt], f"{SHORT[scheme]}, {SHORT_OPT[opt]}")
    fig.legend(*ax.get_legend_handles_labels(), fontsize=6, frameon=False, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, 0.97), handlelength=2.6, columnspacing=1.4)
    ax.set_xscale("log")
    ax.set_xticks([positions[0], 1e-3, 1e-2, 1e-1, 1])
    ax.set_xticklabels(["0", "0.1%", "1%", "10%", "100%"])
    ax.set_xlabel("training steps with the pose revealed")
    ax.set_ylabel("recovered transitions$\\uparrow$")
    ax.set_title("latent $\\rightarrow$ observed credit", fontsize=7.5, pad=2)

    checkpoints = com["checkpoints"]
    positions = [0.5 if c == 0 else c for c in checkpoints]
    for method in com["methods"]:
        scheme, opt = split(method)
        rs = [r for r in com["runs"] if r["method"] == method and r["finite"]]
        still = [summary([r["curve"][i]["argmax_equals_initial"] for r in rs]) for i in range(len(checkpoints))]
        recovered = [summary([r["curve"][i]["successor_accuracy"] for r in rs]) for i in range(len(checkpoints))]
        numbers["commitment"][method] = {"final_argmax_equals_initial": still[-1], "final_recovered": recovered[-1],
                                         "curve": {str(c): {"argmax_equals_initial": s["mean"], "recovered": v["mean"]}
                                                   for c, s, v in zip(checkpoints, still, recovered)}}
        band(axes[2], positions, still, COLORS[scheme], STYLE[opt], f"{SHORT[scheme]}, {SHORT_OPT[opt]}")
        band(axes[3], positions, recovered, COLORS[scheme], STYLE[opt])
    for ax, ylabel, title in ((axes[2], "rows at their initial argmax", "initial choice survives"),
                              (axes[3], "recovered transitions$\\uparrow$", "learning curves")):
        ax.set_xscale("log")
        ax.set_xlabel("updates")
        ax.set_ylabel(ylabel)
        ax.set_xticks([0.5, 10, 100, 1000])
        ax.set_xticklabels(["0", "10", "100", "1000"])
        ax.set_title(title, fontsize=7.5, pad=2)
    axes[2].legend(fontsize=5.8, frameon=False, loc="upper right")
    for ax, letter in zip(axes, "abab"):
        ax.text(-0.2, 1.06, letter, transform=ax.transAxes, fontsize=9, fontweight="bold")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "mechanism.pdf", bbox_inches="tight")
    fig.savefig(OUT / "mechanism.png", dpi=220, bbox_inches="tight")
    fig_c.savefig(OUT / "commitment.pdf", bbox_inches="tight")
    fig_c.savefig(OUT / "commitment.png", dpi=220, bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(2.8, 1.8))
    base = 1e-8
    numbers["gradient_scale"] = {}
    for method in eps["methods"]:
        scheme, _ = split(method)
        lr = eps["selected_lr"][method][str(base)]
        rs = [r for r in eps["runs"] if r["method"] == method and r["eps"] == base and r["lr"] == lr and r["finite"]]
        updates = sorted(int(k) for k in rs[0]["gradient_scale"])
        deciles = np.array([[r["gradient_scale"][str(u)]["log10_deciles"] for u in updates] for r in rs]).mean(0)
        below = np.array([[r["gradient_scale"][str(u)]["fraction_below_eps"] for u in updates] for r in rs]).mean(0)
        ax.fill_between(updates, deciles[:, 0], deciles[:, -1], color=COLORS[scheme], alpha=0.15, lw=0)
        ax.plot(updates, deciles[:, 4], "-", color=COLORS[scheme], lw=1, label=LABEL[scheme])
        numbers["gradient_scale"][method] = {"lr": lr, "final_log10_deciles": deciles[-1].tolist(),
                                             "final_fraction_below_eps": float(below[-1]),
                                             "mean_fraction_below_eps": float(below.mean())}
    ax.axhline(np.log10(base), color="0.4", lw=0.6, ls=":")
    ax.text(updates[-1], np.log10(base) + 0.4, "$\\epsilon$", ha="right", fontsize=6, color="0.4")
    ax.set_xlabel("updates")
    ax.set_ylabel("$\\log_{10}$ gradient scale ($\\sqrt{\\hat v}$)")
    ax.legend(fontsize=5.8, frameon=False, loc="lower left")
    fig.savefig(OUT / "gradient_scale.pdf", bbox_inches="tight")
    fig.savefig(OUT / "gradient_scale.png", dpi=220, bbox_inches="tight")
    (OUT / "mechanism_numbers.json").write_text(json.dumps(numbers, indent=1) + "\n")
    for method, rows in numbers["epsilon"].items():
        print("epsilon", method, {e: f"{r['mean']:.4f} (lr {r['lr']})" for e, r in rows.items()})
    for method, rows in numbers["labels"].items():
        print("labels", method, {f: f"{r['mean']:.3f}" for f, r in rows.items()})
    for method, rows in numbers["commitment"].items():
        print("commitment", method, f"still initial {rows['final_argmax_equals_initial']['mean']:.3f}",
              f"recovered {rows['final_recovered']['mean']:.3f}")
    for method, rows in numbers["gradient_scale"].items():
        print("gradient scale", method, f"median 1e{rows['final_log10_deciles'][4]:.1f}",
              f"below eps {rows['final_fraction_below_eps']:.3f}")


if __name__ == "__main__":
    main()
