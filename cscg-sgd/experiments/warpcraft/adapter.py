"""The shared front end: the leaderboard model's pixel embedding, k-means centroids, normalized top-k soft evidence
for every split, the frequency-based clone allocation and the observation-derived transition support."""

from __future__ import annotations

import gc
import json
import tempfile
from dataclasses import asdict, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .data import recorded_dynamics
from .files import read_json, save_arrays, write_json
from .perception import materialize_frames
from .scoring import evidence


def perceive(dataset, output):
    import jax

    from . import pixel_kmeans_cscg as original

    dataset, output = Path(dataset), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    configuration = read_json(dataset / "configuration.json")
    params = configuration["model_params"]
    with tempfile.TemporaryDirectory(prefix="perception-") as temporary:
        temp = Path(temporary)
        frames = materialize_frames(dataset, "train", temp / "frames.u8")
        rng = np.random.default_rng(params["seed"])
        count = min(params["kmeans_subsample"], len(frames))
        indices = np.arange(len(frames)) if count == len(frames) else rng.choice(len(frames), count, replace=False)
        embedded = original._device_embedding(frames[indices])
        km = original.kmeans_device(embedded, params["n_clusters"], max_iters=params["kmeans_iters"], rng=rng)
        centroids = np.asarray(km.centroids, np.float32)
        save_arrays(output / "centroids.npz", centroids=centroids)
        del km, embedded
        jax.clear_caches()
        gc.collect()
        for split in ("train", "validation", "calibration", "test"):
            if split != "train":
                frames = materialize_frames(dataset, split, temp / f"{split}.u8")
            obs = np.load(dataset / f"{split}_observations.npz")
            support = np.zeros((3, len(centroids), len(centroids)), bool) if split == "train" else None
            soft = np.memmap(temp / "soft.f32", mode="w+", dtype=np.float32, shape=(len(frames), len(centroids)))
            emitted, _ = original._chunked_top_k_evidence(
                frames,
                centroids,
                beta=params["soft_beta"],
                top_k=params["evidence_top_k"],
                chunk_size=params["embed_chunk"],
                soft_out=soft,
                support_out=support,
                actions=obs["actions"],
                walk_ids=obs["walk_ids"],
                active_threshold=params["cscg_soft_active_threshold"],
            )
            ids = np.empty((len(frames), params["evidence_top_k"]), np.int32)
            values = np.empty_like(ids, dtype=np.float32)
            for i in range(0, len(frames), 4096):
                block = np.asarray(soft[i : i + 4096])
                top = np.argpartition(block, -ids.shape[1], axis=1)[:, -ids.shape[1] :]
                ids[i : i + len(block)] = top
                values[i : i + len(block)] = np.take_along_axis(block, top, axis=1)
            save_arrays(
                output / f"{split}_evidence.npz",
                unique_top_ids=ids,
                unique_top_weights=values,
                row_ids=np.arange(len(frames), dtype=np.int32),
                unique_emissions=emitted,
            )
            if split == "train":
                clones = original._clone_counts(
                    emitted,
                    n_clusters=len(centroids),
                    max_clones=params["clones_per_cluster"],
                    total_budget=params["clone_total_budget"],
                )
                save_arrays(output / "clones.npz", n_clones=clones)
                save_arrays(output / "observation_support.npz", support=support)
            del frames, soft, obs
            gc.collect()
    write_json(output / "configuration.json", configuration)


def sink_preserving(planner):
    """The planner with a controller that keeps substochastic rows: paths into the sink have zero likelihood."""
    from . import pixel_kmeans_cscg as original

    class Controller(original.DeviceController):
        def __init__(self, model, cfg, **kwargs):
            super().__init__(model, cfg, **kwargs)
            with jax.enable_x64():
                self._probs_device = jax.device_put(np.asarray(model.transition_matrix, np.float64))
                costs = original._structural_costs(self._probs_device, jnp.asarray(model.state_counts > 0))
                self._discounts_device = jnp.power(self.discount, costs)

    class Wrapper:
        def __getattr__(self, key):
            return getattr(planner, key)

        def reset(self, prompt):
            if planner._controller is None:
                planner._controller = Controller(
                    planner.planner._require_model(),
                    replace(planner.planner._nav_config(), soft_beta=planner.evaluation_soft_beta),
                    stop_mass=planner.planner.goal_stop_mass,
                    max_iterations=planner.max_iterations,
                    discount=planner.discount,
                    evidence_stop_mass=planner.evidence_stop_mass,
                    strong_stop_mass=planner.strong_stop_mass,
                    tolerance=planner.tolerance,
                    controller_seed=planner.controller_seed,
                )
            planner.reset(prompt)

    return Wrapper()


def build_planner(matrix, clones, dataset, perception, folder, method):
    """The leaderboard planner with these transitions; its usage calibration is recomputed on the training walks."""
    from algorithms.cscg.cscg_sgd import filter_usage

    from .pixel_kmeans_cscg import (
        _representative_by_usage,
        build_model_factory,
    )

    configuration = read_json(Path(perception) / "configuration.json")
    observations = np.load(Path(dataset) / "train_observations.npz")
    walks = observations["walk_ids"]
    starts = np.r_[0, np.flatnonzero(np.diff(walks)) + 1]
    lengths = np.diff(np.r_[starts, len(walks)])
    count = min(configuration["model_params"]["usage_frames_per_walk"], int(lengths.min()))
    indices = (starts[:, None] + np.arange(count)).reshape(-1)
    unique, row_ids = evidence(perception, "train", sparse=True)
    usage = np.asarray(
        filter_usage(
            matrix, unique[row_ids[indices]], observations["actions"][indices], n_clones=clones, num_splits=len(starts)
        ),
        dtype=np.float64,
    )
    planner = build_model_factory(None, None, configuration["model_params"])(recorded_dynamics(configuration))
    save_arrays(
        folder / "model.npz",
        transition_matrix=matrix,
        n_clones=clones,
        centroids=np.load(Path(perception) / "centroids.npz")["centroids"],
        state_counts=np.rint(usage).astype(np.int64),
        emission_to_state=_representative_by_usage(usage, clones),
        config_json=np.asarray(json.dumps(asdict(planner.planner.config))),
    )
    planner.load(folder / "model.npz")
    return sink_preserving(planner) if method == "gradcscg" else planner
