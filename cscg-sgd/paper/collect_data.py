"""Collect the paper's data files (data/) from the experiments' results."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
QUEUES = ROOT / "experiments/toy/queues"

REPORTED = ("independent_fits", "independent_consolidation", "initialization_control",
            "consolidation_parents", "consolidation", "extra_fitting_control")
SELECTION = ("selection_empty_room", "selection_softmax_rate", "selection_retuned_rate", "selection_four_color")
TRAINING = ("fit_wall_s", "training_s", "peak_gpu_bytes", "update_s", "history")
EXAMPLE = dict(environment="t_maze", seed=0, method="sgd", trial=9)


def encoded(value):
    return (json.dumps(value, indent=1, allow_nan=False) + "\n").encode()


def queue(name):
    return json.loads((QUEUES / f"{name}.json").read_text())["runs"]


def load(results, config):
    folder = results / "toy/runs" / config["run_id"]
    run = json.loads((folder / "run.json").read_text())
    training = json.loads((folder / "training.json").read_text())
    return folder, run, training


def setting(config):
    """The selection-relevant settings of a run: what differs between the runs of a selection queue."""
    keys = ("method", "task", "init_tau", "tau_train", "learning_rate", "schedule", "n_steps", "em_iterations")
    return {k: config[k] for k in keys if k in config}


def selection(results):
    studies = {}
    for name in SELECTION:
        groups = {}
        for config in queue(name):
            result = results / "toy/runs" / config["run_id"] / "run.json"
            nll = json.loads(result.read_text())["metrics"]["validation_nll_bps"] if result.exists() else None
            groups.setdefault(json.dumps(setting(config), sort_keys=True), []).append(nll)
        rows = [dict(json.loads(k), runs=len(v), failed=v.count(None),
                     mean_validation_nll_bps=None if None in v else statistics.mean(v)) for k, v in groups.items()]
        studies[name] = rows
    return studies


def clone_graph(T, per_observation, observations=9):
    """The strongest stationary flows between clones: the uniform-action transitions, a stationary distribution by power iteration, no self loops, and the flows above a tenth of the largest."""
    T = T[:, :per_observation * observations, :per_observation * observations]
    P = T.mean(0).astype(np.float64)
    pi = np.full(len(P), 1 / len(P))
    for _ in range(5000):
        following = pi @ P
        converged = np.abs(following - pi).sum() < 1e-13
        pi = following
        if converged:
            break
    flow = pi[:, None] * P
    np.fill_diagonal(flow, 0)
    flow = np.where(flow > 0.1 * flow.max(), flow, 0)
    live = np.flatnonzero(flow.sum(0) + flow.sum(1) > 0)
    source, target = np.nonzero(flow[np.ix_(live, live)] > 0)
    return live.tolist(), np.column_stack([source, target]).tolist()


def graphs(results):
    import igraph
    runs = queue("independent_fits") + queue("independent_consolidation")
    examples = {"em": ("cscg_tau", 1), "retuned_softmax": ("gradcscg_adapted", 5), "ours_consolidated": ("cscg_sgd", 1)}
    out = {}
    for key, (method, walk) in examples.items():
        config = next(c for c in runs if c["task"] == "empty_room" and c["method"] == method and c["seed"] == walk
                      and (method != "gradcscg_adapted" or c["schedule"] == "constant")
                      and (method != "cscg_sgd" or c.get("parent_run_id")))
        folder, run, training = load(results, config)
        with np.load(folder / training["selected"]["checkpoint"]) as checkpoint:
            live, edges = clone_graph(checkpoint["T"], config["clones_per_observation"])
        graph = igraph.Graph(n=len(live), edges=[tuple(e) for e in edges])
        xy = np.asarray(graph.layout_kamada_kawai(seed=graph.layout_circle(), maxiter=10000).coords)
        out[key] = dict(run_id=config["run_id"], walk=walk, clones_per_observation=config["clones_per_observation"],
                        active_states=run["metrics"]["active_states"], live_clone_ids=live, edges=edges, xy=xy.tolist())
    return out


def toy(results):
    records = []
    for name in REPORTED:
        for config in queue(name):
            _, run, training = load(results, config)
            records.append(dict(run_id=config["run_id"], config=config, metrics=run["metrics"],
                                training={k: training[k] for k in TRAINING if k in training}))
    return {"toy/runs.json": encoded({"runs": records}),
            "toy/selection.json": encoded(selection(results)),
            "toy/graphs.json": encoded(graphs(results)),
            "toy/exact_navigation.json": (results / "toy/exact_model_navigation.json").read_bytes(),
            "toy/em_probe.json": encoded({name: json.loads((results / "toy/em_probe" / f"{name}.json").read_text())
                                          for name in ("empty_dense", "empty_global")})}


def warpcraft(results):
    study = results / "warpcraft"
    dataset = f"{EXAMPLE['environment']}-s{EXAMPLE['seed']}"
    fit = f"{dataset}-{EXAMPLE['method']}"
    example = study / f"evaluation/{fit}-phase1"
    with np.load(study / f"datasets/{dataset}/geometry.npz", allow_pickle=False) as geometry:
        geometry = {key: value.tolist() for key, value in geometry.items()}
    metadata = dict(**EXAMPLE, fit=fit, geometry=geometry,
                    views=json.loads((study / f"views/{dataset}/views.json").read_text()),
                    evaluation=json.loads((example / "summary.json").read_text()))
    metadata["views"]["dynamics"] = {k: v for k, v in metadata["views"]["dynamics"].items() if v is not None}
    return {"warpcraft/results.json": (study / "results.json").read_bytes(),
            "warpcraft/example.json": encoded(metadata),
            "warpcraft/graph.npz": (example / "graph_nodes.npz").read_bytes(),
            "warpcraft/trajectory.npz": (example / f"trials/{EXAMPLE['trial']:03d}/trajectory.npz").read_bytes(),
            "warpcraft/views.npz": (study / f"views/{dataset}/views.npz").read_bytes()}


EXPERIMENTS = {"toy": toy, "warpcraft": warpcraft}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiments", nargs="+", choices=[*EXPERIMENTS, "all"])
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    args = ap.parse_args()
    names = list(EXPERIMENTS) if "all" in args.experiments else list(dict.fromkeys(args.experiments))
    for name in names:
        files = EXPERIMENTS[name](args.results)
        for relative, payload in files.items():
            target = args.data / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
        print(f"{name}: {len(files)} files -> {args.data}")


if __name__ == "__main__":
    main()
