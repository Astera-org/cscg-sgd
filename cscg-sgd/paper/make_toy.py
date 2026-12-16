"""Summarize the room benchmarks and draw their learned graphs."""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "toy"
OUT = ROOT / "paper" / "figures"
TASKS = {"four_color": "Four-color room", "empty_room": "Empty room"}
METHODS = {
    "tau": ("EM", "#8c8c8c"),
    "recipe": ("gradCSCG", "#d08c60"),
    "recipe-square-x1": ("gradCSCG with our coordinates", "#9ecae1"),
    "softmax-ours": ("Ours with softmax", "#f4a582"),
    "softmax": ("Ours with softmax, retuned", "#c44e52"),
    "sgd": ("Ours", "#4c72b0"),
    "sgd+shrink": ("Ours + consolidation", "#1f3f7a"),
}


def method_key(config):
    method = config["method"]
    if method == "cscg_sgd":
        if config.get("parent_run_id"):
            return "sgd+shrink" if config["usage_reg"] > 0 else "sgd+nopenalty"
        return "sgd" if config["init_tau"] == 2.5 else "sgd-init"
    if method == "gradcscg_adapted":
        if config["schedule"] == "cosine":
            return "softmax-ours" if config["init_tau"] == 2.5 else "softmax-ours-init"
        return "softmax"
    if method == "gradcscg_recipe":
        return "recipe-square-x1" if config.get("coordinates") == "square" else "recipe"
    return "tau"


def load_runs():
    """Every reported room run. walk is "independent" (the ten independent training walks) or "original" (the consolidation control); a consolidation's fit time and peak memory include its parent's."""
    rows = []
    for record in json.loads((DATA / "runs.json").read_text())["runs"]:
        config, training = record["config"], record["training"]
        rows.append(dict(run_id=record["run_id"], task=config["task"], method=method_key(config), seed=config["seed"],
                         walk="independent" if config.get("dataset_id") else "original", config=config,
                         metrics=record["metrics"], training=training, fit_s=training["fit_wall_s"],
                         peak_gb=training["peak_gpu_bytes"] / 1e9))
    by_id = {r["run_id"]: r for r in rows}
    for r in rows:
        parent = r["config"].get("parent_run_id")
        if parent:
            r["fit_s"] += by_id[parent]["fit_s"]
            r["peak_gb"] = max(r["peak_gb"], by_id[parent]["peak_gb"])
    return rows


def nll(r):
    v = r["metrics"]["test_nll_bps"]
    return float("inf") if v == "Infinity" else float(v)


def table(rows):
    summary = {}
    for task in TASKS:
        for key in METHODS:
            rs = [r for r in rows if r["walk"] == "independent" and r["task"] == task and r["method"] == key]
            m = lambda k: st.mean(float(r["metrics"][k]) for r in rs)
            vals = sorted(nll(r) for r in rs)
            summary[f"{task}/{key}"] = dict(
                n=len(rs), nll_median=st.median(vals), nll_max=vals[-1], at_floor=sum(v < 5e-5 for v in vals),
                successor=m("successor_accuracy"), exact=sum(float(r["metrics"]["successor_accuracy"]) == 1.0 for r in rs),
                navigation=m("navigation_success"), active=m("active_states"),
                fit_s=st.mean(r["fit_s"] for r in rs), peak_gb=st.mean(r["peak_gb"] for r in rs))
    return summary


def consolidation_control(rows):
    """Empty room, original training walk, ten initializations: the consolidation phase against the same extra fitting without the usage penalty (same parents, rate and updates)."""
    out = {}
    for key, method in (("consolidation", "sgd+shrink"), ("no_penalty", "sgd+nopenalty")):
        rs = [r for r in rows if r["walk"] == "original" and r["method"] == method]
        m = lambda k: st.mean(float(r["metrics"][k]) for r in rs)
        out[key] = dict(n=len(rs), active_states=m("active_states"), navigation=m("navigation_success"),
                        successor=m("successor_accuracy"), test_nll_median=st.median(nll(r) for r in rs))
    return out


if __name__ == "__main__":
    from make_toy_independent import figure

    runs = load_runs()
    summary = table(runs) | {"original_walk_controls": consolidation_control(runs)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "toy_summary.json").write_text(json.dumps(summary, indent=1))
    for k, v in summary.items():
        print(k, v)
    figure([r for r in runs if r["walk"] == "independent"])
