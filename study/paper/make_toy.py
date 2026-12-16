"""Generate symbolic-room figures and tables from saved benchmark results."""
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
BENCHMARK = ROOT.parent / "cscg-sgd"
sys.path.insert(0, str(BENCHMARK / "paper"))
import make_toy as room_plots

OUT = ROOT / "paper" / "figures"
ORDER = ["tau", "recipe", "recipe-square-x1", "softmax-ours", "softmax", "sgd", "sgd+shrink"]
LABEL = {"tau": "EM", "recipe": "gradCSCG", "recipe-square-x1": "gradCSCG, our coordinates",
         "softmax-ours": "ours, softmax coordinates", "softmax": "ours, softmax retuned", "sgd": "ours",
         "sgd+shrink": "ours + consolidation"}
COLOR = {k: v[1] for k, v in room_plots.METHODS.items()}
FLOOR = np.log2(192) / 400_000
VALIDATION_FLOOR = np.log2(192) / 60_000
plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False})


def runs():
    """The runs on the ten independent training walks of each room."""
    return [r for r in room_plots.load_runs() if r["walk"] == "independent"]


def box_rows(ax, series):
    """One row per (y, color, values): a box over the walks (median, quartiles, 1.5 IQR whiskers) and every walk."""
    for y, color, vals in series:
        ax.boxplot(vals, positions=[y], vert=False, widths=0.62, showfliers=False, patch_artist=True,
                   medianprops=dict(color=color, lw=1.1), boxprops=dict(facecolor=(*to_rgb(color), 0.25),
                   edgecolor=color, lw=0.6), whiskerprops=dict(color=color, lw=0.6), capprops=dict(color=color, lw=0.6))
        ax.scatter(vals, y + np.random.default_rng(int(10 * y)).uniform(-0.2, 0.2, len(vals)), s=3, color=color, lw=0, zorder=3)


def results_figure(rows):
    """Every run: rooms in rows of panels, metrics in columns, methods as labelled rows (EM at the top)."""
    order = ORDER[::-1]
    metrics = [(room_plots.nll, "held-out NLL\n(bits/observation)$\\downarrow$", True),
               (lambda r: 100 * r["metrics"]["successor_accuracy"], "recovered\ntransitions (%)$\\uparrow$", False),
               (lambda r: 100 * r["metrics"]["navigation_success"], "navigation\nsuccess (%)$\\uparrow$", False)]
    fig, axes = plt.subplots(2, 3, figsize=(5.5, 3.1), sharex="col", sharey=True,
                             gridspec_kw=dict(wspace=0.1, hspace=0.32))
    for ri, (task, title) in enumerate((("empty_room", "empty room"), ("four_color", "four-color room"))):
        for ci, (value, xlabel, log) in enumerate(metrics):
            ax = axes[ri, ci]
            series = []
            for y, key in enumerate(order):
                vals = [value(r) for r in rows if r["task"] == task and r["method"] == key]
                assert len(vals) == 10, (task, key)
                series.append((y, COLOR[key], vals))
            box_rows(ax, series)
            if log:
                ax.set_xscale("log")
                ax.axvline(FLOOR, color="0.5", lw=0.6, ls=":", zorder=0)
            ax.tick_params(axis="y", length=0)
            if ri == 1:
                ax.set_xlabel(xlabel)
            if ci == 1:
                ax.set_title(title, fontsize=7)
    axes[0, 0].set_yticks(range(len(order)), [LABEL[k] for k in order])
    axes[0, 0].set_ylim(-0.6, len(order) - 0.4)
    axes[0, 0].set_xlim(8e-6, 0.6)
    axes[0, 0].set_xticks([1e-5, 1e-3, 1e-1])
    axes[0, 1].set_xlim(15, 103)
    axes[0, 2].set_xlim(-3, 103)
    for ax, letter in zip(axes[0], "abc"):
        ax.text(-0.08 if letter != "a" else -0.55, 1.06, letter, transform=ax.transAxes, fontsize=9, fontweight="bold")
    fig.savefig(OUT / "toy_results.pdf", bbox_inches="tight")
    fig.savefig(OUT / "toy_results.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def graphs_figure():
    names = {"em": "tau", "retuned_softmax": "softmax", "ours_consolidated": "sgd+shrink"}
    graphs = {names[k]: g for k, g in json.loads((BENCHMARK / "data" / "toy" / "graphs.json").read_text()).items()}
    palette = plt.get_cmap("Set1")(np.arange(9))
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.35), gridspec_kw=dict(wspace=0.04, width_ratios=[1.2, 1, 1]))
    titles = []
    for ax, key, title in zip(axes, ["tau", "softmax", "sgd+shrink"],
                              ["EM", "ours, softmax retuned", "ours + consolidation"]):
        g = graphs[key]
        xy = np.asarray(g["xy"])
        for a, b in g["edges"]:
            ax.plot(*np.c_[xy[a], xy[b]], color="0.62", lw=0.35, zorder=1)
        ax.scatter(xy[:, 0], xy[:, 1], s=5, lw=0,
                   c=[palette[i // g["clones_per_observation"]] for i in g["live_clone_ids"]], zorder=2)
        active = int(g["active_states"])
        ax.set_aspect("equal")
        ax.axis("off")
        titles.append(f"{title}\n{active} active clones")
    fig.canvas.draw()
    top = max(ax.get_position().y1 for ax in axes)
    for ax, title in zip(axes, titles):
        box = ax.get_position()
        fig.text((box.x0 + box.x1) / 2, top + 0.02, title, ha="center", va="bottom", fontsize=6.5)
    fig.savefig(OUT / "graphs.pdf", bbox_inches="tight")
    fig.savefig(OUT / "graphs.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def curve(rows, method, child=None):
    """Median and range of validation NLL over the 10 walks against update time; consolidation continues its parent."""
    curves = []
    for r in rows:
        if r["task"] != "empty_room" or r["method"] != method:
            continue
        history = r["training"]["history"]
        pts = [(h["training_s"], h["validation_bps"]) for h in history]
        if child:
            kid = next(c for c in rows if c["config"].get("parent_run_id") == r["run_id"] and c["method"] == child)
            t0 = pts[-1][0]
            pts += [(t0 + h["training_s"], h["validation_bps"]) for h in kid["training"]["history"]]
        curves.append(pts)
    grid = np.unique(np.concatenate([[t for t, _ in c] for c in curves]))
    vals = np.array([np.interp(grid, [t for t, _ in c], [v for _, v in c], left=np.nan) for c in curves])
    return grid, np.nanmedian(vals, 0), np.nanmin(vals, 0), np.nanmax(vals, 0)


def dynamics_figure(rows, numbers):
    factorial = json.loads((BENCHMARK / "paper" / "figures" / "factorial_summary.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(4.3, 2.0), gridspec_kw=dict(width_ratios=[1.0, 1.0], wspace=0.55))
    ax = axes[0]
    series = []
    for i, tau in enumerate((2.5, 20.0, 100.0)):
        for offset, key in ((0, "sgd"), (1, "softmax-ours")):
            method = key if tau == 2.5 else key + "-init"
            vals = [room_plots.nll(r) for r in rows if r["task"] == "empty_room" and r["method"] == method
                    and float(r["config"]["init_tau"]) == tau]
            assert len(vals) == 10
            series.append((3 * i + offset, COLOR[key], vals))
    series.append((9.4, COLOR["softmax"], [room_plots.nll(r) for r in rows if r["task"] == "empty_room" and r["method"] == "softmax"]))
    box_rows(ax, series)
    ax.text(1.5e-4, 0, "square-root coordinates", color=COLOR["sgd"], fontsize=6, va="center", ha="left")
    ax.text(3e-2, 1, "softmax coordinates", color=COLOR["softmax-ours"], fontsize=6, va="center", ha="right")
    ax.axhline(8.45, color="0.8", lw=0.6)
    ax.axvline(FLOOR, color="0.5", lw=0.6, ls=":", zorder=0)
    ax.set_xscale("log")
    ax.set_xlim(8e-6, 0.6)
    ax.set_xticks([1e-5, 1e-3, 1e-1])
    ax.set_ylim(9.9, -0.6)
    ax.set_yticks([0.5, 3.5, 6.5, 9.4], ["$\\tau$ = 2.5", "$\\tau$ = 20", "$\\tau$ = 100", "softmax,\nretuned"])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("test NLL (bits/observation)$\\downarrow$")
    numbers["factorial"] = factorial["factorial"]

    ax = axes[1]
    numbers["curves"] = {}
    for method, child, label in (("sgd", "sgd+shrink", "ours (+ consolidation)"), ("softmax-ours", None, "ours, softmax coordinates"),
                                 ("softmax", None, "ours, softmax retuned")):
        t, med, lo, hi = curve(rows, method, child)
        ax.plot(t, med, "-o" if method != "softmax" else "-", ms=2.5, color=COLOR[method], lw=1.1, label=label)
        ax.fill_between(t, lo, hi, color=COLOR[method], alpha=0.18, lw=0)
        below = next((float(x) for x, v in zip(t, med) if v < 1e-3), None)
        numbers["curves"][method] = {"final_s": float(t[-1]), "final_median": float(med[-1]), "first_below_1e-3_s": below}
    for method in ("tau", "recipe"):
        pts = []
        for r in rows:
            if r["task"] != "empty_room" or r["method"] != method:
                continue
            seconds = r["training"]["update_s"] if method == "tau" else r["training"]["training_s"]
            pts.append((seconds, r["metrics"]["validation_nll_bps"]))
        ax.plot(*zip(*pts), "o", ms=3, color=COLOR[method], label=f"{LABEL[method]} (end of training)")
        numbers["curves"][method] = {"update_s_median": st.median(p[0] for p in pts),
                                     "validation_median": st.median(p[1] for p in pts)}
    ax.axhline(VALIDATION_FLOOR, color="0.5", lw=0.6, ls=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([20, 50, 100, 200, 500], ["20", "50", "100", "200", "500"])
    ax.minorticks_off()
    ax.set_xlabel("update time (s, one GPU)")
    ax.set_ylabel("validation NLL (bits/observation)$\\downarrow$")
    ax.legend(fontsize=6, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    for a, letter in zip(axes, "ab"):
        a.text(-0.16, 1.02, letter, transform=a.transAxes, fontsize=9, fontweight="bold")
    fig.savefig(OUT / "dynamics.pdf", bbox_inches="tight")
    fig.savefig(OUT / "dynamics.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def sci(v):
    """Small NLLs in LaTeX scientific notation, the rest with two significant digits."""
    if v >= 1e-3:
        return f"{v:.2g}"
    exponent = int(np.floor(np.log10(v)))
    return f"${v / 10 ** exponent:.1f}\\times10^{{{exponent}}}$"


def table(rows, numbers):
    exact_nav = json.loads((BENCHMARK / "data" / "toy" / "exact_navigation.json").read_text())
    lines = [r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
             r"& \multicolumn{2}{c}{recovered transitions} & at & held-out NLL & navi- & active & time & memory \\",
             r"Method & mean$\uparrow$ & exact$\uparrow$ & floor$\uparrow$ & median (bits)$\downarrow$ & gation$\uparrow$ & clones "
             r"& (min)$\downarrow$ & (GB)$\downarrow$ \\", r"\midrule"]
    numbers["table"] = {}
    for task, title in (("empty_room", "Empty room (192 states, 1,944 clones)"),
                        ("four_color", "Four-color room (192 states, 768 clones)")):
        lines.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\emph{{{title}}}}} \\")
        for key in ORDER:
            rs = [r for r in rows if r["task"] == task and r["method"] == key]
            succ = [r["metrics"]["successor_accuracy"] for r in rs]
            vals = [room_plots.nll(r) for r in rs]
            row = {"successor_mean": float(np.mean(succ)), "exact": sum(s == 1.0 for s in succ),
                   "at_floor": sum(v < 5e-5 for v in vals), "nll_median": float(st.median(vals)),
                   "navigation": float(np.mean([r["metrics"]["navigation_success"] for r in rs])),
                   "active": float(np.mean([r["metrics"]["active_states"] for r in rs])),
                   "minutes": float(st.median(r["fit_s"] for r in rs) / 60), "peak_gb": float(max(r["peak_gb"] for r in rs))}
            numbers["table"][f"{task}/{key}"] = row
            lines.append(f"{LABEL[key]} & {100 * row['successor_mean']:.1f}\\% & {row['exact']}/10 & {row['at_floor']}/10 & "
                         f"{sci(row['nll_median'])} & {100 * row['navigation']:.1f}\\% & {row['active']:.0f} & "
                         f"{row['minutes']:.1f} & {row['peak_gb']:.1f} \\\\")
        lines.append(rf"exact world model & 100\% & & & & {100 * exact_nav[task]['navigation_success']:.1f}\% & 192 & & \\")
        if task == "empty_room":
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "toy_table.tex").write_text("\n".join(lines) + "\n")
    numbers["exact_navigation"] = exact_nav


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = runs()
    numbers = {"controls": json.loads((BENCHMARK / "paper" / "figures" / "toy_summary.json").read_text())["original_walk_controls"]}
    graphs_figure()
    results_figure(rows)
    dynamics_figure(rows, numbers)
    table(rows, numbers)
    numbers["em_probe"] = json.loads((BENCHMARK / "data" / "toy" / "em_probe.json").read_text())
    cpu = json.loads((ROOT / "data" / "cpu_time.json").read_text())
    numbers["cpu_time"] = {"machine": cpu["machine"], "walk": cpu["walk"], "cpu_minutes": cpu["cpu_fit_wall_s"] / 60,
                           "gpu_minutes": cpu["gpu_fit_wall_s"] / 60, "slowdown": cpu["cpu_fit_wall_s"] / cpu["gpu_fit_wall_s"],
                           "runs": {r["phase"]: {"cpu": r["cpu"], "gpu": r["gpu"]} for r in cpu["runs"]}}
    (OUT / "toy_numbers.json").write_text(json.dumps(numbers, indent=1) + "\n")
    print(json.dumps(numbers["curves"], indent=1))


if __name__ == "__main__":
    main()
