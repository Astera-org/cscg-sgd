"""Short checks of the paper's real experiment paths."""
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


def replay_warpcraft():
    """Replay the archived actions, independent of training or action selection."""
    import msgspec
    from experiments.warpcraft.data import resolved
    from experiments.warpcraft.env_adapter import MazeEnv
    from experiments.warpcraft.levels import bank_path, load_benchmark_level

    folder = BENCH / "data" / "warpcraft"
    example = read(folder / "example.json")
    world = example["environment"]
    path = str(bank_path(world))
    level = load_benchmark_level(world, path)
    dynamics = resolved(example["seed"])[2]
    # The study numbers trials within one room, starting at zero.
    dynamics = msgspec.structs.replace(dynamics, noise_seed=dynamics.noise_seed + example["trial"])
    with np.load(folder / "trajectory.npz") as trial:
        env = MazeEnv.from_level(level, config=dynamics, bank_path=path, env_id=world, exec_mode=0)
        try:
            env.reset()
            for kind in ("goal", "start"):
                x, y, z, yaw = map(float, trial[kind + "_pose"])
                env.teleport(x=x, y=y, z=z, yaw=yaw)
                np.testing.assert_array_equal(env.render(), trial[kind + "_obs"])
            poses = [env.agent_pose()]
            for action in trial["actions"]:
                env.step_control(int(action))
                poses.append(env.agent_pose())
            np.testing.assert_array_equal(np.asarray(poses, dtype=np.float32), trial["poses"])
        finally:
            env.close()


def warpcraft(root, world):
    """Exercise both training phases and one navigation trial per method."""
    from experiments.warpcraft import data, dependencies, evaluate, fit_gradcscg, fit_sgd, views

    dataset, features = root / "data", root / "features"
    cfg = json.loads(data.CONFIG.read_text())
    cfg["train"].update(n_walks=24, steps_per_walk=32)
    cfg["eval"].update(n_starts=1, goals=[0])
    cfg["model"].update(
        n_clusters=16,
        kmeans_iters=2,
        kmeans_subsample=128,
        embed_chunk=128,
        clone_total_budget=32,
        usage_frames_per_walk=8,
        cscg_steps=2,
        shrink_steps=2,
        cscg_batch_size=4,
        cscg_chunk_len=16,
        cscg_data_parallel=False,
    )
    settings = root / "settings.json"
    settings.write_text(json.dumps(cfg))
    splits = {k: (offset, 1) for k, (offset, _) in data.SPLITS.items()}
    with patch.object(data, "CONFIG", settings), patch.object(data, "SPLITS", splits):
        data.collect(dataset, world, 0)
    with np.load(dataset / "train_observations.npz") as obs, np.load(dataset / "train_truth.npz") as truth:
        # Compare the recorded turns with the change in yaw before adding sensor noise.
        yaw = truth["poses"][:, 3]
        delta = np.diff(yaw)
        turn = np.arctan2(np.sin(delta), np.cos(delta))
        valid = np.diff(obs["walk_ids"]) == 0
        seed = np.random.SeedSequence(cfg["train"]["noise_seed"]).spawn(2)[1]
        noise = np.random.default_rng(seed).normal(0, cfg["train"]["v_turn_noise_std"], len(yaw))
        np.testing.assert_array_equal(
            obs["v_turn"][:-1][valid], (turn + noise[:-1]).astype(np.float32)[valid]
        )
    views.capture_views(dataset, root / "views", resolution=64)
    dependencies.visual_adapter().perceive(dataset, features)
    for method in ("sgd", "softmax", "gradcscg"):
        fit = root / method
        if method == "gradcscg":
            with (
                patch.dict(fit_gradcscg.JOINT, steps=2, chunk=16),
                patch.dict(fit_gradcscg.FINAL_STEPS, {world: 2}),
            ):
                fit_gradcscg.fit(dataset, features, fit)
        else:
            fit_sgd.fit(dataset, features, fit, method)
        out = fit / "navigation"
        evaluate.evaluate(dataset, features, fit, 1, method, out)
        assert json.loads((out / "summary.json").read_text())["trials"] == 1
        with np.load(out / "trials/000/trajectory.npz") as path:
            assert len(path["poses"]) == len(path["actions"]) + 1
        print("Passed", world, method, flush=True)


def check():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["small", "toy", "warpcraft", "warpcraft-gpu", "all"], default="all", nargs="?")
    args = parser.parse_args()
    if args.group == "warpcraft-gpu":
        os.environ["JAX_PLATFORMS"] = "cuda"
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        import jax

        if jax.default_backend() != "gpu":
            raise RuntimeError("warpcraft-gpu requires JAX with CUDA support.")
    else:
        os.environ["JAX_PLATFORMS"] = "cpu"
    if args.group == "warpcraft":
        # This group requires the optional engine, so keep it out of the default suite.
        sys.path.insert(0, str(BENCH))
        replay_warpcraft()
    if args.group == "warpcraft-gpu":
        sys.path.insert(0, str(BENCH))
        for world in ("t_maze", "hard_square_10x10"):
            with tempfile.TemporaryDirectory(prefix="warpcraft-smoke-") as folder:
                warpcraft(Path(folder), world)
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
    print("Smoke checks passed:", args.group, flush=True)


if __name__ == "__main__":
    check()
