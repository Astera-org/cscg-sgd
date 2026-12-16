"""3D (WarpCraft) figure and three-arm table (Section 7)."""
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
    numbers = {}
    lines = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
             r"& & \multicolumn{2}{c}{success (of 150)$\uparrow$} & reached & test NLL & spatial \\",
             r"Environment & Method & first phase & final & (final)$\uparrow$ & (bits/obs.)$\downarrow$ & spread (m)$\downarrow$ \\", r"\midrule"]
    for env, env_label in ENVS.items():
        for i, (arm, label) in enumerate(ARMS.items()):
            def pick(phase):
                rs = sorted((r for r in rows if r["environment"] == env and r["method"] == arm and r["phase"] == phase),
                            key=lambda r: r["seed"])
                assert [r["seed"] for r in rs] == [0, 1, 2]
                return rs
            p0, p1 = pick(0), pick(1)
            row = {"first_phase": sum(r["successes"] for r in p0), "final": sum(r["successes"] for r in p1),
                   "final_per_seed": [r["successes"] for r in p1], "reached": sum(r["reached"] for r in p1),
                   "nll": st.mean(r["scores"]["test"]["nll_bps"] for r in p1),
                   "rms": st.mean(r["occupancy_weighted_spatial_rms_m"] for r in p1)}
            numbers[f"{env}/{arm}"] = row
            lines.append(f"{env_label if i == 0 else ''} & {label} & {row['first_phase']} ({row['first_phase'] / 1.5:.0f}\\%) & "
                         f"{row['final']} ({row['final'] / 1.5:.0f}\\%) & {row['reached']} & {row['nll']:.2f} & {row['rms']:.2f} \\\\")
        if env == "t_maze":
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "warpcraft_table.tex").write_text("\n".join(lines) + "\n")
    numbers["paired_navigation"] = readout["paired_navigation"]
    (OUT / "warpcraft_numbers.json").write_text(json.dumps(numbers, indent=1) + "\n")
    seed_table(rows)
    paired_table(readout["paired_navigation"])
    return numbers


SHORT = {"sgd": "ours", "softmax": "softmax coordinates", "gradcscg": "gradCSCG"}


def seed_table(rows):
    """Appendix: every fit at both endpoints (successes of 50), and final test NLL and spatial spread per seed."""
    lines = [r"\begin{tabular}{@{}lrrrrrrrrrrrr@{}}", r"\toprule",
             r"& \multicolumn{6}{c}{successes (of 50)$\uparrow$} & \multicolumn{3}{c}{test NLL$\downarrow$} "
             r"& \multicolumn{3}{c}{spread (m)$\downarrow$} \\",
             r"\cmidrule(lr){2-7}\cmidrule(lr){8-10}\cmidrule(l){11-13}",
             r"& \multicolumn{3}{c}{first phase} & \multicolumn{3}{c}{final} & \multicolumn{3}{c}{final} & \multicolumn{3}{c}{final} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(l){11-13}",
             r"Method & 0 & 1 & 2 & 0 & 1 & 2 & 0 & 1 & 2 & 0 & 1 & 2 \\", r"\midrule"]
    for env, env_label in ENVS.items():
        lines.append(rf"\multicolumn{{13}}{{@{{}}l}}{{\emph{{{env_label}}}}} \\")
        for arm in ARMS:
            def pick(phase):
                return sorted((r for r in rows if r["environment"] == env and r["method"] == arm and r["phase"] == phase),
                              key=lambda r: r["seed"])
            p0, p1 = pick(0), pick(1)
            cells = ([str(r["successes"]) for r in p0] + [str(r["successes"]) for r in p1]
                     + [f"{r['scores']['test']['nll_bps']:.2f}" for r in p1]
                     + [f"{r['occupancy_weighted_spatial_rms_m']:.2f}" for r in p1])
            lines.append(f"{SHORT[arm]} & " + " & ".join(cells) + " \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "warpcraft_seeds.tex").write_text("\n".join(lines) + "\n")


def paired_table(paired):
    """Appendix: paired outcomes of the same 150 final-endpoint tasks per environment (summed over seeds)."""
    lines = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
             r"A & B & both succeed & only A & only B & neither \\", r"\midrule"]
    pairs = [("sgd", "softmax"), ("sgd", "gradcscg"), ("softmax", "gradcscg")]
    for env, env_label in ENVS.items():
        lines.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\emph{{{env_label}}}}} \\")
        for a, b in pairs:
            rs = [r for r in paired if r["environment"] == env and r["phase"] == 1 and (r["left"], r["right"]) == (a, b)]
            assert len(rs) == 3
            tot = {k: sum(r[k] for r in rs) for k in ("both_success", "left_only_success", "right_only_success", "both_failure")}
            assert sum(tot.values()) == 150
            lines.append(f"{SHORT[a]} & {SHORT[b]} & {tot['both_success']} & "
                         f"{tot['left_only_success']} & {tot['right_only_success']} & {tot['both_failure']} \\\\")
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
