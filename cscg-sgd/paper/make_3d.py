"""3D (WarpCraft) figure and table, from data/warpcraft (paper/collect_data.py warpcraft).

The table covers the first three training seeds, as in the abstract.
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from warpcraft_drawing import BLUE, LANDMARK_COLORS, ORANGE, TEAL, floorplan, outcome_label, scene_views

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "warpcraft"
OUT = ROOT / "paper" / "figures"

SHOWCASE = dict(data=DATA, condition="motion noise ±5%", max_field_m=1.5)
LINK = "#5B6E6B"

ENVS = {"t_maze": "T-maze", "hard_square_10x10": r"Square room 10$\times$10"}
ARMS = {"sgd": r"Ours", "gradcscg": r"gradCSCG~\cite{nikzad2026differentiable}"}
SEEDS = (0, 1, 2)
def warpcraft_table():
    rec = json.loads((DATA / "results.json").read_text())
    summary, lines = {}, []
    for env, env_label in ENVS.items():
        block = {}
        for arm in ARMS:
            rs = sorted((r for r in rec["rows"] if r["environment"] == env and r["method"] == arm and r["phase"] == 1
                         and r["seed"] in SEEDS), key=lambda r: r["seed"])
            assert [r["seed"] for r in rs] == list(SEEDS) and all(r["trials"] == 50 for r in rs)
            assert all(r["scores"]["test"]["finite"] for r in rs)
            succ, trials = sum(r["successes"] for r in rs), sum(r["trials"] for r in rs)
            nll = [r["scores"]["test"]["nll_bps"] for r in rs]
            rms = [r["occupancy_weighted_spatial_rms_m"] for r in rs]
            block[arm] = dict(successes=succ, trials=trials, success_rate=succ / trials,
                              successes_per_seed=[r["successes"] for r in rs], fits=[r["fit"] for r in rs],
                              nll_mean=st.mean(nll), nll_sd=st.stdev(nll), nll_per_seed=nll,
                              rms_mean=st.mean(rms), rms_sd=st.stdev(rms), rms_per_seed=rms)
        best = dict(succ=max(block, key=lambda a: block[a]["success_rate"]),
                    nll=min(block, key=lambda a: block[a]["nll_mean"]),
                    rms=min(block, key=lambda a: block[a]["rms_mean"]))
        for i, (arm, s) in enumerate(block.items()):
            def bold(key, text, arm=arm):
                return rf"\textbf{{{text}}}" if best[key] == arm else text
            success = bold("succ", f"{s['successes']}/{s['trials']} ({100 * s['success_rate']:.0f}\\%)")
            nll, rms = bold("nll", f"{s['nll_mean']:.2f}"), bold("rms", f"{s['rms_mean']:.2f}")
            lines.append(f"{env_label if i == 0 else ''} & {ARMS[arm]} & {success} & {nll} & {rms} \\\\")
            summary[f"{env}/{arm}"] = s
        lines.append(r"\midrule")
    lines.pop()
    tex = "\n".join([
        r"\begin{tabular}{llrrr}\toprule",
        r"Environment & Method & Navigation success $\uparrow$ & Held-out NLL (bits/obs) $\downarrow$ & Spatial spread (m) $\downarrow$ \\\midrule",
        *lines,
        r"\bottomrule\end{tabular}", ""])
    (OUT / "warpcraft_table.tex").write_text(tex)
    (OUT / "warpcraft_summary.json").write_text(json.dumps(dict(
        source=str((DATA / "results.json").relative_to(ROOT)), endpoint="phase 1 (final usage)",
        condition="Five percent motion and turn noise in collection and navigation",
        nll="common held-out score (test split, uniform clone initial distribution), mean +/- sample SD over 3 seeds",
        rms="occupancy-weighted within-clone spatial RMS on calibration walks, mean +/- sample SD over 3 seeds",
        rows=summary), indent=1))
    for k, s in summary.items():
        print(f"{k:28s} {s['successes']:3d}/{s['trials']} ({100 * s['success_rate']:.1f}%) seeds {s['successes_per_seed']} "
              f"nll {s['nll_mean']:.3f}±{s['nll_sd']:.3f} rms {s['rms_mean']:.3f}±{s['rms_sd']:.3f}")


def landmarks_on_top(ax, geometry):
    """Redraw the scene landmarks above the clone cloud so they stay visible."""
    origin, scale = geometry["grid_origin"], float(geometry["cell_scale"])
    for index, (row, col) in enumerate(geometry["target_cells"]):
        xy = origin + scale * (np.asarray([col, row]) + .5)
        ax.scatter(*xy, marker="s", s=22, color=LANDMARK_COLORS[index % len(LANDMARK_COLORS)],
                   edgecolors="black", linewidths=.5, zorder=6)


def clone_map(ax, geometry, nodes, max_field_m):
    """Calibrated clone centroids + strongest forward link per clone (display edges, action 0)."""
    floorplan(ax, geometry)
    pos = nodes["physical_layout"]
    radius = np.sqrt(np.maximum(0, np.trace(nodes["covariance_xy"], axis1=1, axis2=2)))
    active = nodes["active"] & np.isfinite(pos).all(axis=1)
    shown = active if max_field_m is None else active & (radius <= max_field_m)
    forward = nodes["display_edge_action"] == 0
    src, tgt = nodes["display_edge_source"][forward], nodes["display_edge_target"][forward]
    keep = shown[src] & shown[tgt]
    ax.add_collection(LineCollection(list(np.stack([pos[src[keep]], pos[tgt[keep]]], 1)),
                                     colors=LINK, linewidths=.3, alpha=.5, zorder=2))
    ax.scatter(*pos[shown].T, s=.6, color=TEAL, linewidths=0, alpha=.75, zorder=3, rasterized=True)
    landmarks_on_top(ax, geometry)
    return dict(active=int(active.sum()), shown=int(shown.sum()), broad=int((active & ~shown).sum()),
                links=int(keep.sum()))


def executed_route(ax, geometry, trajectory, result):
    floorplan(ax, geometry)
    poses = trajectory["native_poses"]
    ax.plot(poses[:, 0], poses[:, 1], color=BLUE, lw=1.4, zorder=3, solid_capstyle="round")
    moved = np.flatnonzero(np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1) > 1e-5)
    for i in moved[np.linspace(0, len(moved) - 1, min(5, len(moved)), dtype=int)[1:-1]]:
        d = poses[i + 1, :2] - poses[i, :2]
        ax.annotate("", xy=poses[i, :2] + .75 * d, xytext=poses[i, :2] + .25 * d, zorder=4,
                    arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=.8, mutation_scale=7))
    start, goal = poses[0], trajectory["goal_pose"]
    heading = np.array([np.sin(start[3]), np.cos(start[3])])
    ax.annotate("", xy=start[:2] + 1.8 * heading, xytext=start[:2], zorder=5,
                arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1., mutation_scale=7))
    ax.scatter(*start[:2], s=30, color=TEAL, edgecolors="white", linewidths=.6, zorder=6)
    ax.add_patch(Circle(goal[:2], .8, facecolor="none", edgecolor=ORANGE, lw=.7, zorder=5))
    ax.scatter(*goal[:2], s=70, marker="*", color=ORANGE, edgecolors="white", linewidths=.4, zorder=7)


def crop_bounds(geometry, margin=.6):
    """Find the traversable cells and add a margin for plotting."""
    grid, origin, scale = geometry["grid"], geometry["grid_origin"], float(geometry["cell_scale"])
    walls = ((grid >= ord("a")) & (grid <= ord("t"))) | ((grid >= ord("0")) & (grid <= ord("8")))
    rows, cols = np.where(~walls)
    return (origin[0] + cols.min() * scale - margin, origin[0] + (cols.max() + 1) * scale + margin,
            origin[1] + rows.min() * scale - margin, origin[1] + (rows.max() + 1) * scale + margin)


def showcase(spec=SHOWCASE, width=7.0):
    """Draw the start view, clone graph and example navigation trajectory."""
    metadata = json.loads((spec["data"] / "example.json").read_text())
    geometry = {key: np.asarray(value) for key, value in metadata["geometry"].items()}
    nodes = dict(np.load(spec["data"] / "graph.npz", allow_pickle=False))
    trial = metadata["trial"]
    result = next(r for r in metadata["evaluation"]["results"]
                  if r["trial_id"] == trial)
    assert result["success"] and result["stopped"]
    trajectory = dict(np.load(spec["data"] / "trajectory.npz", allow_pickle=False))
    pictures = scene_views(spec["data"] / "views.npz", metadata["views"], trial, trajectory)

    W, mw = width, 2.95 * width / 7.0
    x0, x1, y0, y1 = crop_bounds(geometry)
    mh = mw * (y1 - y0) / (x1 - x0)
    b0 = .03
    H = mh + .21 + b0
    fig = plt.figure(figsize=(W, H))
    ax_in = lambda x, y, w, h: fig.add_axes((x / W, y / H, w / W, h / H))
    v = (mh - .17) / 2
    gap = (W - .02 - v - 2 * mw) / 2
    for i, (kind, color, label) in enumerate((("start", TEAL, r"$\bf{a}$  Start view"), ("goal", ORANGE, "Goal view"))):
        ax = ax_in(.01, b0 + (1 - i) * (v + .17), v, v)
        ax.imshow(pictures[kind], interpolation="lanczos")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set(color=color, lw=1.4)
        ax.set_title(label, loc="left", fontsize=7.5, pad=2.5)
    map_ax, route_ax = ax_in(.01 + v + gap, b0, mw, mh), ax_in(.01 + v + 2 * gap + mw, b0, mw, mh)
    counts = clone_map(map_ax, geometry, nodes, spec["max_field_m"])
    executed_route(route_ax, geometry, trajectory, result)
    for ax in (map_ax, route_ax):
        ax.set(xlim=(x0, x1), ylim=(y0, y1))
    map_ax.set_title(r"$\bf{b}$  Our learned clone graph", loc="left", fontsize=7.5, pad=2.5)
    route_ax.set_title(r"$\bf{c}$  Navigation using our learned model", loc="left", fontsize=7.5, pad=2.5)
    txt = dict(fontsize=7, color="#333333", va="top", linespacing=1.25)
    xm, ym = x0 + .9, y1 - .9
    map_ax.text(xm, ym, spec["condition"], **txt)
    map_ax.legend(handles=[Line2D([], [], marker="o", ls="", color=TEAL, ms=2.5, label="clone"),
                           Line2D([], [], color=LINK, lw=.8, label="forward transition")],
                  loc="upper right", frameon=False, fontsize=7, handlelength=1.2, borderaxespad=.3,
                  handletextpad=.4, labelspacing=.25)
    route_ax.text(xm, ym, f"{outcome_label(result)}\n{result['n_actions']} actions, {result['path_length_m']:.0f} m",
                  **txt)
    route_ax.legend(handles=[Line2D([], [], marker="o", ls="", color=TEAL, ms=4, label="start"),
                             Line2D([], [], marker="*", ls="", color=ORANGE, ms=6, label="goal"),
                             Line2D([], [], color=BLUE, lw=1.4, label="route")],
                    loc="upper right", frameon=False, fontsize=7, handlelength=1.2, borderaxespad=.3,
                    handletextpad=.4, labelspacing=.25)
    sx, sy = x0 + .9, y0 + (y1 - y0) * .62
    route_ax.plot([sx, sx + 5], [sy, sy], color="#333333", lw=1.2, solid_capstyle="butt")
    route_ax.text(sx + 2.5, sy + .4, "5 m", ha="center", va="bottom", fontsize=7, color="#333333")
    base = OUT / "warpcraft"
    fig.savefig(base.with_suffix(".pdf"), dpi=600)
    fig.savefig(base.with_suffix(".png"), dpi=300)
    plt.close(fig)
    meta = dict(condition=spec["condition"], example=str((spec["data"] / "example.json").relative_to(ROOT)),
                views=str((spec["data"] / "views.npz").relative_to(ROOT)),
                trial=trial, outcome=result, graph=counts,
                graph_rule=f"active clones (expected calibration visits >= 1), field RMS filter {spec['max_field_m']} m; "
                           "strongest outgoing forward transition per clone (p >= .05, no self links) between them",
                positions="posterior-weighted calibration centroids; pose used for display only, never by the agent",
                views_note="512 px re-renders at the saved start/goal poses; the agent saw 64x64 frames")
    print("showcase", json.dumps(dict(trial=trial, **counts, actions=result["n_actions"],
                                path_m=round(result["path_length_m"], 1))))
    return meta


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42})
    OUT.mkdir(parents=True, exist_ok=True)
    warpcraft_table()
    (OUT / "warpcraft_figure.json").write_text(json.dumps(showcase(), indent=1))
