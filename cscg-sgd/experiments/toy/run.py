"""One run of a queue: fit, evaluate on the test data and record the result (invoked by worker.py)."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import jax
import numpy as np
from common import read_json, write_json
from evaluate import evaluate_model
from train import fit_gradient, fit_tau


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--queue", type=Path, required=True)
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()
    config = read_json(args.queue)["runs"][args.index]
    output = args.root / "runs" / config["run_id"]
    output.mkdir(parents=True, exist_ok=True)
    dataset = args.root / "datasets" / config.get("dataset_id", config["task"])
    info = read_json(dataset / "dataset.json")
    data = dict(np.load(dataset / "train.npz"))
    validation = dict(np.load(dataset / "validation.npz"))
    clones = np.full(info["n_observations"], config["clones_per_observation"], dtype=np.int32)
    if config["method"] == "gradcscg_recipe":
        from reference import fit_reference as fit
    else:
        fit = fit_tau if config["method"] == "cscg_tau" else fit_gradient
    begin = time.perf_counter()
    T, pi, training = fit(data, validation, clones, info["n_actions"], config, output)
    training["fit_wall_s"] = time.perf_counter() - begin
    training["peak_gpu_bytes"] = max((d.memory_stats() or {}).get("peak_bytes_in_use", 0) for d in jax.devices())
    write_json(output / "training.json", training)
    metrics = {"validation_nll_bps": training["selected"]["validation_bps"]}
    if config["stage"] == "final":   # selection (pilot) runs are scored on validation only
        metrics |= evaluate_model(T, pi, clones, dataset, output / "evaluation", task=config["task"])
    write_json(output / "run.json", {"run_id": config["run_id"], "config": config, "metrics": metrics})
    print({"run_id": config["run_id"], **metrics}, flush=True)


if __name__ == "__main__":
    main()
