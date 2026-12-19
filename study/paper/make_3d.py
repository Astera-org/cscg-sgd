"""3D (WarpCraft) figure and three-arm tables (Section 7 and Appendix E), over every training seed in the readout."""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT.parent / "cscg-sgd"
sys.path.insert(0, str(BENCHMARK / "paper"))
import make_3d as room_plots

OUT = ROOT / "paper" / "figures"
ENVS = {"t_maze": "T-maze", "hard_square_10x10": r"Square room 10$\times$10"}
ARMS = {"sgd": "ours", "softmax": "ours, softmax coordinates", "gradcscg": "gradCSCG"}


def table():
    readout = json.loads((BENCHMARK / "data" / "warpcraft" / "results.json").read_text())
    rows = readout["rows"]
    seeds = sorted({r["seed"] for r in rows})
    tasks = 50 * len(seeds)
    numbers = {"seeds": seeds}
    lines = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
             rf"& & \multicolumn{{2}}{{c}}{{success (of {tasks})$\uparrow$}} & reached & test NLL & spatial \\",
             r"Environment & Method & first phase & final & (final)$\uparrow$ & (bits/obs.)$\downarrow$ & spread (m)$\downarrow$ \\", r"\midrule"]
    for env, env_label in ENVS.items():
        for i, (arm, label) in enumerate(ARMS.items()):
            p0, p1 = pick(rows, env, arm, 0, seeds), pick(rows, env, arm, 1, seeds)
            row = {"first_phase": sum(r["successes"] for r in p0), "final": sum(r["successes"] for r in p1),
                   "final_per_seed": [r["successes"] for r in p1], "reached": sum(r["reached"] for r in p1),
                   "nll": st.mean(r["scores"]["test"]["nll_bps"] for r in p1),
                   "rms": st.mean(r["occupancy_weighted_spatial_rms_m"] for r in p1)}
            numbers[f"{env}/{arm}"] = row
            lines.append(f"{env_label if i == 0 else ''} & {label} & {row['first_phase']} ({100 * row['first_phase'] / tasks:.0f}\\%) & "
                         f"{row['final']} ({100 * row['final'] / tasks:.0f}\\%) & {row['reached']} & {row['nll']:.2f} & {row['rms']:.2f} \\\\")
        if env == "t_maze":
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "warpcraft_table.tex").write_text("\n".join(lines) + "\n")
    numbers["paired_navigation"] = readout["paired_navigation"]
    (OUT / "warpcraft_numbers.json").write_text(json.dumps(numbers, indent=1) + "\n")
    seed_table(rows, seeds)
    paired_table(rows, readout["paired_navigation"], seeds)
    return numbers


SHORT = {"sgd": "ours", "softmax": "softmax coordinates", "gradcscg": "gradCSCG"}
PAIRS = [("sgd", "softmax"), ("sgd", "gradcscg"), ("softmax", "gradcscg")]


def pick(rows, env, arm, phase, seeds):
    rs = sorted((r for r in rows if r["environment"] == env and r["method"] == arm and r["phase"] == phase),
                key=lambda r: r["seed"])
    assert [r["seed"] for r in rs] == seeds
    return rs


def seed_table(rows, seeds):
    """Appendix: every fit. Per seed and arm: successes (of 50) at both endpoints, final test NLL and spatial spread."""
    lines = [r"\begin{tabular}{@{}lrrrrrrrrrrrrr@{}}", r"\toprule",
             r"& & \multicolumn{4}{c}{ours} & \multicolumn{4}{c}{softmax coordinates} & \multicolumn{4}{c}{gradCSCG} \\",
             r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}\cmidrule(l){11-14}",
             r"Environment & seed" + " & first & final & NLL & spread" * 3 + r" \\", r"\midrule"]
    for env, env_label in ENVS.items():
        for k, seed in enumerate(seeds):
            cells = []
            for arm in ARMS:
                r0, r1 = (pick(rows, env, arm, phase, seeds)[k] for phase in (0, 1))
                cells += [str(r0["successes"]), str(r1["successes"]), f"{r1['scores']['test']['nll_bps']:.2f}",
                          f"{r1['occupancy_weighted_spatial_rms_m']:.2f}"]
            lines.append(f"{env_label if k == 0 else ''} & {seed} & " + " & ".join(cells) + " \\\\")
        if env == "t_maze":
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "warpcraft_seeds.tex").write_text("\n".join(lines) + "\n")


def paired_table(rows, paired, seeds):
    """Appendix: paired outcomes of the same final-endpoint tasks per environment (summed over seeds), and the seeds
    on which A succeeds on more tasks than B, on fewer, and on as many."""
    tasks = 50 * len(seeds)
    lines = [r"\begin{tabular}{@{}llrrrrc@{}}", r"\toprule",
             rf"& & \multicolumn{{4}}{{c}}{{tasks (of {tasks})}} & seeds \\", r"\cmidrule(lr){3-6}",
             r"A & B & both succeed & only A & only B & neither & A:B:tie \\", r"\midrule"]
    for env, env_label in ENVS.items():
        lines.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{{env_label}}}}} \\")
        for a, b in PAIRS:
            rs = [r for r in paired if r["environment"] == env and r["phase"] == 1 and (r["left"], r["right"]) == (a, b)]
            assert sorted(r["seed"] for r in rs) == seeds
            tot = {k: sum(r[k] for r in rs) for k in ("both_success", "left_only_success", "right_only_success", "both_failure")}
            assert sum(tot.values()) == tasks
            diffs = [x["successes"] - y["successes"] for x, y in zip(pick(rows, env, a, 1, seeds), pick(rows, env, b, 1, seeds))]
            wins, losses = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
            lines.append(f"{SHORT[a]} & {SHORT[b]} & {tot['both_success']} & {tot['left_only_success']} & "
                         f"{tot['right_only_success']} & {tot['both_failure']} & {wins}:{losses}:{len(diffs) - wins - losses} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "warpcraft_paired.tex").write_text("\n".join(lines) + "\n")


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42})
    OUT.mkdir(parents=True, exist_ok=True)
    numbers = table()
    room_plots.OUT = OUT
    room_plots.showcase(width=5.5)
    for env in ENVS:
        print(env, {arm: (numbers[f"{env}/{arm}"]["first_phase"], numbers[f"{env}/{arm}"]["final"]) for arm in ARMS})


if __name__ == "__main__":
    main()
