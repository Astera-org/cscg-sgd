"""Short CPU checks of the paper's real experiment paths."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parent
ARX = ROOT / "study" / "experiments"
BENCH = ROOT / "cscg-sgd"
TOY = BENCH / "experiments" / "toy"


def run(*args, cwd=ROOT):
    subprocess.run([sys.executable, *map(str, args)], cwd=cwd, check=True)


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data))


def check_main_learner():
    from algorithms.cscg.cscg_sgd import CscgSgdConfig, cscg_sgd
    rng = np.random.default_rng(2)
    observations = rng.integers(0, 3, 64, dtype=np.int32)
    actions = rng.integers(0, 2, 64, dtype=np.int32)
    config = CscgSgdConfig(n_clones=2, n_steps=2, batch_size=2, chunk_len=6, data_parallel=False)
    for evidence in (observations, np.eye(3, dtype=np.float32)[observations]):
        result = cscg_sgd(evidence, actions, config, n_observations=3, n_actions=2, sequence_lengths=[32, 32])
        assert result.T.shape == (2, 6, 6) and np.isfinite(result.T).all()
        np.testing.assert_allclose(result.T.sum(axis=-1), 1.0, atol=1e-6)
    print("Passed cscg_sgd on hard and soft observations", flush=True)


def small():
    sys.path.insert(0, str(ARX))
    import adam_eps, batch_size, commitment, credit_scaling, latent_credit, simplex, small_room

    target = np.array([0.5, 0.3, 0.2])
    model = simplex.Mixture(np.eye(3) * 0.7 + 0.1, target)
    for scheme in simplex.SCHEMES:
        path, _ = simplex.run_gd(model, scheme, [0.8, 0.1, 0.1], 0.01, 3)
        assert len(path) == 4 and np.isfinite(path).all()
    run(ARX / "retraction_order.py")
    walk, counts = small_room.walk, credit_scaling.expected_counts
    def short_counts(matrix, problem):
        return counts(matrix, problem | {k: problem[k][:256] for k in ("obs", "acts")})
    with (patch.object(small_room, "STEPS", 2),
          patch.object(small_room, "walk", lambda n, seed: walk(601 if n == 4000 else n, seed)),
          patch.object(credit_scaling, "expected_counts", short_counts),
          patch.object(credit_scaling, "CHECKPOINTS", [0, 2]),
          patch.object(commitment, "CHECKPOINTS", [0, 2]),
          patch.object(adam_eps, "STATS_EVERY", 1), patch.object(batch_size, "STATS_EVERY", 1)):
        checks = [
            (small_room.fit_and_score, ("sqrt-adam", 0.06, 0)),
            (adam_eps.job, ("softmax-adam", 0.03, 0, 1e-12)),
            (latent_credit.job, ("sqrt-adam", 0.06, 0, 0.1)),
            (commitment.job, ("sqrt-gd", 40, 0)),
            (batch_size.job, ("softmax-adam", 0.03, 0, 4, 1e-300)),
            (credit_scaling.job, ("sqrt-adam", 0.06, 0)),
        ]
        for fn, args in checks:
            result = fn(*args)
            assert result["finite"], fn.__module__
            if "test_bps" in result:
                assert np.isfinite(result["test_bps"])
            print("Passed", fn.__module__, flush=True)
    with tempfile.TemporaryDirectory() as folder:
        dest = Path(folder) / "eg.json"
        run(ARX / "eg_diagnostic.py", "--output", dest)
        assert read(dest)["first_nonfinite_update"] == 45


def compact_dataset(task, path):
    import dataset
    real_walk = dataset.walk
    def shortened(successor, emission, lengths, seed):
        if lengths == [400000] and seed != 70000:
            sizes = [10000]
        elif lengths == [64] * 128:
            sizes = lengths
        else:
            sizes = [512] * len(lengths)
        return real_walk(successor, emission, sizes, seed)
    with patch.object(dataset, "walk", shortened):
        dataset.make_dataset(task, path, 1042)
    info = read(path / "dataset.json")
    for split in info["lengths"]:
        with np.load(path / (split + ".npz")) as arrays:
            info["lengths"][split] = arrays["lengths"].tolist()
    for name in ("navigation", "navigation_truth"):
        p = path / (name + ".npz")
        with np.load(p) as arrays:
            subset = {k: arrays[k][:2] for k in arrays}
        np.savez_compressed(p, **subset)
    info["navigation_trials"] = 2
    write(path / "dataset.json", info)


def short_config(original):
    result = dict(original, clones_per_observation=2)
    for key, value in dict(n_steps=2, chunk_len=16, batch_size=4, em_iterations=1,
                           viterbi_iterations=1, em_segment_length=100).items():
        if key in result:
            result[key] = value
    if result["method"] == "gradcscg_recipe":
        result.update(anchor_joint_steps=1, anchor_finalize_steps=1)
    return result


def toy(root):
    import shutil
    sys.path[:0] = [str(ARX), str(TOY)]
    import collect_empty_room_eps, cpu_time
    datasets = root / "datasets"
    for task in ("four_color", "empty_room"):
        compact_dataset(task, datasets / task)
    shutil.copytree(datasets / "empty_room", datasets / "empty_room-d1")
    all_runs = read(TOY / "queues/independent_fits.json")["runs"]
    configs = {}
    for record in all_runs:
        if record["dataset_id"] == "four_color-d1" and record["method"] not in configs:
            cfg = short_config(record)
            cfg["dataset_id"] = "four_color"
            configs[record["method"]] = cfg
    assert set(configs) == {"cscg_sgd", "gradcscg_adapted", "cscg_tau", "gradcscg_recipe"}
    eps = short_config(read(ARX / "queues/empty_room_eps.json")["runs"][0])
    queue = root / "tiny-queue.json"
    write(queue, {"runs": list(configs.values()) + [eps]})
    run(TOY / "worker.py", "--queue", queue, "--root", root, "--cpu", "--workers", 1)
    for cfg in [*configs.values(), eps]:
        result = read(root / "runs" / cfg["run_id"] / "run.json")
        assert np.isfinite(result["metrics"]["test_nll_bps"]), cfg["run_id"]

    eps_queue = root / "epsilon.json"
    write(eps_queue, {"runs": [eps]})
    with patch.object(collect_empty_room_eps, "QUEUE", eps_queue), patch.object(sys, "argv", [
            "collect_empty_room_eps", str(root), "--output", str(root / "epsilon-results.json")]):
        collect_empty_room_eps.main()
    parent_pair = [r for r in read(cpu_time.ROOM_RUNS)["runs"] if
                   r["config"].get("dataset_id") == cpu_time.WALK and
                   r["config"]["method"] == "cscg_sgd" and r["config"]["init_tau"] == 2.5]
    assert len(parent_pair) == 2
    for row in parent_pair:
        row["config"] = short_config(row["config"])
    source = root / "timing-input.json"
    write(source, {"runs": parent_pair})
    with patch.object(cpu_time, "ROOM_RUNS", source), patch.object(sys, "argv", [
            "cpu_time", "--root", str(root), "--output", str(root / "cpu.json")]):
        cpu_time.main()
    assert len(read(root / "cpu.json")["runs"]) == 2
    run(TOY / "exact_model_navigation.py", datasets, root / "navigation.json")
    assert set(read(root / "navigation.json")) == {"empty_room", "four_color"}
    for mode in ("global_scan", "dense_update"):
        dest = root / (mode + ".json")
        run(TOY / "em_memory_probe.py", "--data", datasets / "empty_room", "--clones", 2,
            "--mode", mode, "--segment", 100, "--iters", 1, "--out", dest)
        assert read(dest)["wall_s"] > 0


def check():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["small", "toy", "all"], default="all", nargs="?")
    args = parser.parse_args()
    os.environ["JAX_PLATFORMS"] = "cpu"
    if args.group in ("small", "all"):
        check_main_learner()
        small()
    if args.group in ("toy", "all"):
        with tempfile.TemporaryDirectory(prefix="sphere-smoke-") as folder:
            try:
                toy(Path(folder))
            except Exception:
                for log in sorted(Path(folder).glob("logs/*.log")):
                    print(log.name, log.read_text()[-1600:], file=sys.stderr)
                raise
    print("CPU smoke checks passed:", args.group, flush=True)


if __name__ == "__main__":
    check()
