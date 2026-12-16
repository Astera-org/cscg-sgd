from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from functools import partial
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .kmeans import kmeans_device as kmeans_device
from .simulate import STOP, ObsPacket


@dataclass(frozen=True, eq=False)
class CscgModel:
    """A trained CSCG plus the per-latent-state pose maps the navigator needs."""

    transition_matrix: np.ndarray
    """Action-conditional transition counts/probs, shape (n_actions, S, S)."""
    n_clones: np.ndarray
    """Clones per emission, int array of shape (K,); S == n_clones.sum()."""
    centroids: np.ndarray
    """K-Means centroids mapping FPVs to emissions, shape (K, D)."""
    mean_xy: np.ndarray
    """Mean (x, y) of each latent state, shape (S, 2); NaN for unvisited states."""
    mean_yaw: np.ndarray
    """Circular-mean yaw of each latent state, shape (S,); NaN for unvisited."""
    state_counts: np.ndarray
    """Timesteps decoded to each latent state, int shape (S,)."""


@dataclass(frozen=True)
class NavConfig:
    """Planning/closed-loop tunables for the CSCG navigator — the online
    `CscgNavigationController` and the `run_navigation` batch driver (in `convenience`).
    No rendering knobs."""

    n_plans: int
    """Number of independent navigation runs (each a fresh random spawn)."""
    n_legs: int
    """Goal-directed legs per run (each picks a new goal from the believed clone)."""
    localize_steps: int
    """Random-walk steps used to localize the belief before the first leg."""
    edge_min_prob: float
    """Transitions below this probability are not planning edges."""
    max_plan_steps: int
    """Goals must be within this many plan hops of the believed start clone."""
    max_leg_steps: int
    """Hard cap on executed actions per leg before giving up."""
    random_action_eps: float
    """Probability of overriding the planned action with a random one (anti-stuck)."""
    frames_per_step: int = 1
    """Intermediate frames recorded per control step (smoothing only)."""
    popcode_k: int = 1
    """Active clones that vote on the action; 1 == single MAP clone."""
    soft_beta: float | None = None
    """If set, localize with soft K-Means evidence at this inverse temperature;
    None uses hard nearest-centroid evidence."""


@dataclass(frozen=True, eq=False)
class NavigationDecision:
    """One benchmark-style policy decision from the current belief."""

    action: int | None
    """Action to execute, or None when the goal is reached/unreachable."""
    current: int
    """Current MAP clone."""
    goal: int
    """Goal clone."""
    reached: bool
    """True when the current MAP clone is the goal clone."""
    status: str
    """Human-readable decision status."""
    route: np.ndarray
    """Believed route from a voting clone to the goal."""
    voters: list[int]
    """Voting clones ordered by belief mass."""


@dataclass(frozen=True)
class CscgNavModelConfig:
    """Pose-free quickstart-style CSCG-SGD-SE config for the online entry."""

    n_clusters: int = 256
    kmeans_iters: int = 300
    clones_per_cluster: int = 10
    cscg_learning_rate: float = 0.3
    cscg_steps: int = 300
    cscg_batch_size: int = 256
    cscg_data_parallel: bool = True
    cscg_chunk_len: int = 160
    cscg_init_tau: float = 5.0
    cscg_usage_reg: float = 0.05
    cscg_sparse_transition_support: bool = True
    cscg_soft_active_threshold: float = 1e-3
    cscg_verbose_every: int = 50
    kmeans_subsample: int = 512_000
    """K-means is fit on a uniform sample of at most this many frames; the centroids
    converge well below the full count, so this caps the one resident (sample, D)
    embedding instead of materializing the whole walk."""
    embed_chunk: int = 262_144
    """Frames embedded per device call when assigning/soft-assigning the full walk."""
    decode_num_splits: int | None = None
    """Viterbi segment count; ``None`` derives it from the walk structure (one
    independent segment per walk), which is exact and memory-bounded at scale."""
    edge_min_prob: float = 0.05
    max_plan_steps: int = 100
    max_leg_steps: int = 100
    random_action_eps: float = 0.0
    popcode_k: int = 5
    soft_beta: float = 100.0
    seed: int = 0


class CscgNavigationModel:
    """Trainable online planner that adapts train.ken navigation to eval.ken."""

    def __init__(self, config: CscgNavModelConfig | None = None) -> None:
        self.config = config or CscgNavModelConfig()
        self._model: CscgModel | None = None
        self._controller: object | None = None
        self._emission_to_state: np.ndarray | None = None
        self._goal: int | None = None
        self._last_action: int | None = None

    def _nav_config(self) -> NavConfig:
        return NavConfig(
            n_plans=1,
            n_legs=1,
            localize_steps=0,
            edge_min_prob=self.config.edge_min_prob,
            max_plan_steps=self.config.max_plan_steps,
            max_leg_steps=self.config.max_leg_steps,
            random_action_eps=self.config.random_action_eps,
            popcode_k=self.config.popcode_k,
            soft_beta=self.config.soft_beta,
        )

    def _require_model(self) -> CscgModel:
        if self._model is None:
            raise RuntimeError("CscgNavigationModel.fit must be called before reset/act.")
        return self._model

    def load(self, path: str | Path) -> None:
        """Populate this instance in place from a :meth:`save` checkpoint (no training).

        Also restores the saved config (the trained hyperparameters are authoritative), and
        clears the per-trial controller/goal so the next :meth:`reset` rebuilds them.
        """
        with np.load(path, allow_pickle=False) as archive:
            self.config = CscgNavModelConfig(**json.loads(str(archive["config_json"])))
            n_clones = np.asarray(archive["n_clones"], dtype=np.int32)
            n_states = int(n_clones.sum())
            self._model = CscgModel(
                transition_matrix=np.asarray(archive["transition_matrix"]),
                n_clones=n_clones,
                centroids=np.asarray(archive["centroids"]),
                mean_xy=np.full((n_states, 2), np.nan, dtype=np.float64),
                mean_yaw=np.full((n_states,), np.nan, dtype=np.float64),
                state_counts=np.asarray(archive["state_counts"], dtype=np.int64),
            )
            self._emission_to_state = np.asarray(archive["emission_to_state"], dtype=np.int64)
        self._controller = None
        self._goal = None
        self._last_action = None


_PRECISION = jax.lax.Precision.HIGHEST


@jax.jit
def _waterfill(
    frequencies: jax.Array,
    max_clones: jax.Array,
    extra_clones: jax.Array,
) -> jax.Array:
    allocated = jnp.ones(frequencies.shape, dtype=jnp.int32)

    def allocate(_: int, counts: jax.Array) -> jax.Array:
        scores = jnp.where(
            counts < max_clones,
            frequencies / counts.astype(frequencies.dtype),
            -jnp.inf,
        )
        return counts.at[jnp.argmax(scores)].add(1)

    return jax.lax.fori_loop(0, extra_clones, allocate, allocated)


@partial(jax.jit, static_argnames=("top_k",))
def _top_k_rows(
    block: jax.Array,
    *,
    top_k: int,
) -> tuple[jax.Array, jax.Array]:
    values, indices = jax.lax.top_k(block, top_k)
    normalizer = jnp.maximum(
        values.sum(axis=1, keepdims=True),
        jnp.finfo(values.dtype).tiny,
    )
    return indices, values / normalizer


@jax.jit
def _filter_step(
    probabilities: jax.Array,
    alpha: jax.Array,
    likelihood: jax.Array,
    action: jax.Array,
) -> jax.Array:
    propagated = probabilities[action].T @ alpha
    belief = propagated * likelihood
    mass = belief.sum()
    belief = jnp.where(mass > 0.0, belief, likelihood)
    return belief / jnp.maximum(
        belief.sum(),
        jnp.finfo(belief.dtype).tiny,
    )


@jax.jit
def _incoming_support(
    probabilities: jax.Array,
    states: jax.Array,
) -> jax.Array:
    return probabilities[:, :, states].sum(axis=(0, 1))


@jax.jit
def _structural_costs(
    probabilities: jax.Array,
    active: jax.Array,
) -> jax.Array:
    n_actions = probabilities.shape[0]
    active_count = jnp.maximum(active.sum(), 1)
    reversibility: list[jax.Array] = []
    for action in range(n_actions):
        inverse_scores: list[jax.Array] = []
        for inverse in range(n_actions):
            if inverse == action:
                continue
            cycle_mass = jnp.sum(
                probabilities[action] * probabilities[inverse].T,
                axis=1,
            )
            inverse_scores.append(jnp.sum(jnp.where(active, cycle_mass, 0.0)) / active_count)
        reversibility.append(jnp.max(jnp.stack(inverse_scores)))
    reverse = jnp.stack(reversibility)
    scale = reverse.mean()
    return 1.0 + jnp.where(
        scale > jnp.finfo(reverse.dtype).eps,
        reverse / scale,
        0.0,
    )


@jax.jit
def _solve_value_iteration(
    probabilities: jax.Array,
    available: jax.Array,
    action_discounts: jax.Array,
    goal_mask: jax.Array,
    max_iterations: jax.Array,
    tolerance: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    def q_values(value: jax.Array) -> jax.Array:
        expected = probabilities @ value
        values = action_discounts[:, None] * expected
        values = jnp.where(available, values, 0.0)
        return jnp.where(goal_mask[None, :], 1.0, values)

    def condition(
        carry: tuple[jax.Array, jax.Array, jax.Array],
    ) -> jax.Array:
        iteration, _, delta = carry
        return (iteration < max_iterations) & (delta > tolerance)

    def update(
        carry: tuple[jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        iteration, value, _ = carry
        updated = jnp.max(q_values(value), axis=0)
        updated = jnp.where(goal_mask, 1.0, updated)
        return (
            iteration + 1,
            updated,
            jnp.max(jnp.abs(updated - value)),
        )

    initial = (
        jnp.asarray(0, dtype=jnp.int32),
        goal_mask.astype(probabilities.dtype),
        jnp.asarray(jnp.inf, dtype=probabilities.dtype),
    )
    iterations, value, _ = jax.lax.while_loop(
        condition,
        update,
        initial,
    )
    return q_values(value), iterations


@jax.jit
def _emission_evidence(
    embedding: jax.Array,
    centroids: jax.Array,
    centroid_norms: jax.Array,
    beta: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    scores = (
        -jnp.float32(2.0)
        * jnp.matmul(
            embedding,
            centroids.T,
            precision=_PRECISION,
        )
        + centroid_norms[None, :]
    )
    relative = scores - jnp.min(scores, axis=1, keepdims=True)
    weights = jnp.exp(-beta * relative / embedding.shape[1])
    evidence = weights / jnp.sum(weights, axis=1, keepdims=True)
    return evidence[0], jnp.argmin(scores[0])


@jax.jit
def _batch_emission_evidence(
    frames_u8: jax.Array,
    centroids: jax.Array,
    beta: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    embedding = frames_u8.astype(jnp.float32) / jnp.float32(255.0)
    centroid_norms = jnp.sum(centroids**2, axis=1)
    scores = (
        -jnp.float32(2.0)
        * jnp.matmul(
            embedding,
            centroids.T,
            precision=_PRECISION,
        )
        + centroid_norms[None, :]
    )
    emissions = jnp.argmin(scores, axis=1).astype(jnp.int32)
    relative = scores - jnp.min(scores, axis=1, keepdims=True)
    weights = jnp.exp(-beta * relative / embedding.shape[1])
    return emissions, weights / jnp.sum(weights, axis=1, keepdims=True)


@jax.jit
def _state_likelihood(
    evidence: jax.Array,
    state_emissions: jax.Array,
) -> jax.Array:
    return evidence[state_emissions]


@jax.jit
def _hard_emission(
    embedding: jax.Array,
    centroids: jax.Array,
    centroid_norms: jax.Array,
) -> jax.Array:
    scores = (
        -jnp.float32(2.0)
        * jnp.matmul(
            embedding,
            centroids.T,
            precision=_PRECISION,
        )
        + centroid_norms[None, :]
    )
    return jnp.argmin(scores[0])


@partial(jax.jit, static_argnames=("popcode_k",))
def _plan_summary(
    alpha: jax.Array,
    action_values: jax.Array,
    reachable: jax.Array,
    goal_mask: jax.Array,
    stop_mask: jax.Array,
    *,
    popcode_k: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    masked = jnp.where(reachable, alpha, -jnp.inf)
    voters = jnp.argsort(masked, stable=False)[::-1][:popcode_k]
    voter_weights = jnp.where(reachable[voters], alpha[voters], 0.0)
    voter_weights /= jnp.maximum(
        voter_weights.sum(),
        jnp.finfo(alpha.dtype).tiny,
    )
    action_scores = action_values[:, voters] @ voter_weights
    return (
        jnp.argmax(alpha),
        jnp.where(goal_mask, alpha, 0.0).sum(),
        jnp.where(stop_mask, alpha, 0.0).sum(),
        action_scores,
        voters,
    )


def _clone_counts(
    emissions: np.ndarray,
    *,
    n_clusters: int,
    max_clones: int,
    total_budget: int,
) -> np.ndarray:
    if not n_clusters <= total_budget <= n_clusters * max_clones:
        raise ValueError("total clone budget must lie between one and max_clones per cluster")
    frequencies = np.bincount(
        np.asarray(emissions, dtype=np.int64),
        minlength=n_clusters,
    ).astype(np.float32)
    return np.asarray(
        _waterfill(
            jnp.asarray(frequencies),
            jnp.asarray(max_clones, dtype=jnp.int32),
            jnp.asarray(total_budget - n_clusters, dtype=jnp.int32),
        ),
        dtype=np.int32,
    )


def _device_embedding(frames: np.ndarray) -> jax.Array:
    flat = np.ascontiguousarray(frames.reshape(len(frames), -1))
    devices = jax.devices()
    embedding_nbytes = flat.size * np.dtype(np.float32).itemsize
    if len(devices) > 1 and embedding_nbytes > 6 * 1000**3 and len(flat) % len(devices) == 0:
        mesh = jax.sharding.Mesh(np.asarray(devices), ("device",))
        rows = jax.sharding.NamedSharding(
            mesh,
            jax.sharding.PartitionSpec("device", None),
        )
        frames_device = jax.device_put(flat, rows)
    else:
        frames_device = jax.device_put(flat)
    normalization = jax.device_put(np.arange(256, dtype=np.float32) / np.float32(255.0))
    return normalization[frames_device]


def _chunked_top_k_evidence(
    frames: np.ndarray,
    centroids: np.ndarray,
    *,
    beta: float,
    top_k: int,
    chunk_size: int,
    soft_out: np.ndarray | None = None,
    support_out: np.ndarray | None = None,
    actions: np.ndarray | None = None,
    walk_ids: np.ndarray | None = None,
    active_threshold: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    n_frames = len(frames)
    n_clusters = len(centroids)
    emissions = np.empty(n_frames, dtype=np.int64)
    soft = np.zeros((n_frames, n_clusters), dtype=np.float32) if soft_out is None else soft_out
    if soft.shape != (n_frames, n_clusters) or soft.dtype != np.float32 or not soft.flags.writeable:
        raise ValueError("soft_out has an incompatible shape, dtype, or mode")
    if support_out is not None:
        if (
            support_out.ndim != 3
            or support_out.shape[1:] != (n_clusters, n_clusters)
            or support_out.dtype != np.bool_
            or actions is None
            or walk_ids is None
            or actions.shape != (n_frames,)
            or walk_ids.shape != (n_frames,)
        ):
            raise ValueError("support accumulation inputs are incompatible")
        support_out.fill(False)
    centroids_device = jax.device_put(np.asarray(centroids, dtype=np.float32))
    beta_device = jnp.asarray(beta, dtype=jnp.float32)
    for start in range(0, n_frames, chunk_size):
        stop = min(start + chunk_size, n_frames)
        frame_block = np.ascontiguousarray(frames[start:stop].reshape(stop - start, -1))
        emission_device, evidence_device = _batch_emission_evidence(
            jax.device_put(frame_block),
            centroids_device,
            beta_device,
        )
        indices_device, values_device = _top_k_rows(
            evidence_device,
            top_k=top_k,
        )
        indices = np.asarray(indices_device, dtype=np.int64)
        values = np.asarray(values_device, dtype=np.float32)
        emissions[start:stop] = np.asarray(
            emission_device,
            dtype=np.int64,
        )
        soft[start:stop][
            np.arange(stop - start)[:, None],
            indices,
        ] = values
        if support_out is not None:
            assert actions is not None
            assert walk_ids is not None
            _accumulate_observation_support(
                support_out,
                source_indices=indices[:-1],
                source_values=values[:-1],
                destination_indices=indices[1:],
                destination_values=values[1:],
                actions=actions[start : stop - 1],
                valid=(walk_ids[start : stop - 1] == walk_ids[start + 1 : stop]),
                active_threshold=active_threshold,
            )
            if start > 0:
                previous = np.asarray(soft[start - 1])
                previous_indices = np.flatnonzero(previous)
                previous_values = previous[previous_indices]
                _accumulate_observation_support(
                    support_out,
                    source_indices=previous_indices[None, :],
                    source_values=previous_values[None, :],
                    destination_indices=indices[:1],
                    destination_values=values[:1],
                    actions=actions[start - 1 : start],
                    valid=np.asarray(
                        [walk_ids[start - 1] == walk_ids[start]],
                        dtype=np.bool_,
                    ),
                    active_threshold=active_threshold,
                )
    if support_out is not None:
        _complete_observation_support(support_out)
    return emissions, soft


def _accumulate_observation_support(
    support: np.ndarray,
    *,
    source_indices: np.ndarray,
    source_values: np.ndarray,
    destination_indices: np.ndarray,
    destination_values: np.ndarray,
    actions: np.ndarray,
    valid: np.ndarray,
    active_threshold: float,
) -> None:
    if len(actions) == 0:
        return
    grid_shape = (
        len(actions),
        source_indices.shape[1],
        destination_indices.shape[1],
    )
    action_grid = np.broadcast_to(actions[:, None, None], grid_shape)
    source_grid = np.broadcast_to(source_indices[:, :, None], grid_shape)
    destination_grid = np.broadcast_to(
        destination_indices[:, None, :],
        grid_shape,
    )
    active = (
        valid[:, None, None]
        & (source_values[:, :, None] > active_threshold)
        & (destination_values[:, None, :] > active_threshold)
    )
    support[
        action_grid[active],
        source_grid[active],
        destination_grid[active],
    ] = True


def _complete_observation_support(support: np.ndarray) -> None:
    for action in range(len(support)):
        pair = support[action]
        if not pair.any():
            pair.fill(True)
            continue
        observed_rows = pair.any(axis=1)
        observed_destinations = pair.any(axis=0)
        pair[~observed_rows] = observed_destinations


def _representative_by_usage(
    usage: np.ndarray,
    n_clones: np.ndarray,
) -> np.ndarray:
    starts = np.concatenate(([0], np.cumsum(n_clones, dtype=np.int64)))
    width = int(n_clones.max())
    offsets = np.arange(width, dtype=np.int64)
    indices = starts[:-1, None] + offsets[None, :]
    valid = offsets[None, :] < n_clones[:, None]
    safe_indices = np.minimum(indices, len(usage) - 1)
    scores = np.where(valid, usage[safe_indices], -np.inf)
    return starts[:-1] + np.argmax(scores, axis=1)


def _supported_goal_clones(
    model: CscgModel,
    emission: int,
    *,
    min_count: int,
    min_fraction_of_max: float,
) -> np.ndarray:
    starts = np.concatenate(([0], np.cumsum(model.n_clones, dtype=np.int64)))
    siblings = np.arange(
        starts[emission],
        starts[emission + 1],
        dtype=np.int64,
    )
    counts = np.asarray(model.state_counts[siblings], dtype=np.int64)
    threshold = max(
        float(min_count),
        min_fraction_of_max * float(counts.max()),
    )
    supported = siblings[counts >= threshold]
    if supported.size == 0:
        supported = siblings[np.asarray([int(np.argmax(counts))])]
    return supported


@dataclass(frozen=True)
class ShrinkConfig:
    steps: int
    learning_rate: float
    usage_reg: float


class PixelKmeansCscgModel(CscgNavigationModel):
    def __init__(
        self,
        config: CscgNavModelConfig,
        *,
        clone_total_budget: int,
        evidence_top_k: int,
        goal_min_count: int,
        goal_min_fraction_of_max: float,
        goal_stop_mass: float,
        shrink: ShrinkConfig,
        usage_frames_per_walk: int,
    ) -> None:
        super().__init__(config)
        self.clone_total_budget = int(clone_total_budget)
        self.evidence_top_k = int(evidence_top_k)
        self.goal_min_count = int(goal_min_count)
        self.goal_min_fraction_of_max = float(goal_min_fraction_of_max)
        self.goal_stop_mass = float(goal_stop_mass)
        self.shrink = shrink
        self.usage_frames_per_walk = int(usage_frames_per_walk)
        if shrink.steps < 0:
            raise ValueError("shrink_steps must be nonnegative")
        if shrink.learning_rate <= 0.0 or shrink.usage_reg < 0.0:
            raise ValueError("invalid shrink learning rate or regularization")
        if self.usage_frames_per_walk < 2:
            raise ValueError("usage_frames_per_walk must be at least two")


class DeviceController:
    def __init__(
        self,
        model: CscgModel,
        cfg: NavConfig,
        *,
        stop_mass: float,
        max_iterations: int,
        discount: float,
        evidence_stop_mass: float,
        strong_stop_mass: float,
        tolerance: float,
        controller_seed: int,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.stop_mass = float(stop_mass)
        self.max_iterations = int(max_iterations)
        self.discount = float(discount)
        self.evidence_stop_mass = float(evidence_stop_mass)
        self.strong_stop_mass = float(strong_stop_mass)
        self.tolerance = float(tolerance)
        self.controller_seed = int(controller_seed)
        if max_iterations < 1 or not 0.0 < discount < 1.0:
            raise ValueError("invalid value-iteration parameters")
        if not 0.0 <= stop_mass <= strong_stop_mass <= 1.0:
            raise ValueError("invalid goal belief thresholds")
        if cfg.soft_beta is None:
            raise ValueError("soft evidence requires a positive beta")

        with jax.enable_x64():
            transition = jax.device_put(np.asarray(model.transition_matrix, dtype=np.float64))
            row_mass = transition.sum(axis=2, keepdims=True)
            self._probs_device = transition / jnp.maximum(
                row_mass,
                jnp.finfo(transition.dtype).tiny,
            )
            self.n_actions = int(transition.shape[0])
            self._available_device = row_mass[:, :, 0] > 0.0
            costs = _structural_costs(
                self._probs_device,
                jnp.asarray(model.state_counts > 0),
            )
            action_costs = np.asarray(costs, dtype=np.float64)
            self._discounts_device = jax.device_put(np.power(self.discount, action_costs).astype(np.float64))

        centroids = np.asarray(model.centroids, dtype=np.float32)
        state_emissions = np.repeat(
            np.arange(len(model.n_clones), dtype=np.int32),
            model.n_clones,
        )
        n_states = int(model.n_clones.sum())
        self._centroids_device = jax.device_put(centroids)
        self._centroid_norms_device = jnp.sum(
            self._centroids_device**2,
            axis=1,
        )
        self._state_emissions_device = jax.device_put(state_emissions)
        self._soft_beta_device = jnp.asarray(
            cfg.soft_beta,
            dtype=jnp.float32,
        )
        self._goal_mask = np.zeros(n_states, dtype=np.bool_)
        self._stop_mask = np.zeros(n_states, dtype=np.bool_)
        self._goal_mask_device = jax.device_put(self._goal_mask)
        self._stop_mask_device = jax.device_put(self._stop_mask)
        with jax.enable_x64():
            self._action_values_device = jnp.zeros(
                (self.n_actions, n_states),
                dtype=jnp.float64,
            )
        self._reachable_device = jnp.zeros(n_states, dtype=jnp.bool_)
        self._value_cache: dict[
            tuple[int, ...],
            tuple[jax.Array, jax.Array],
        ] = {}
        self._alpha_device: jax.Array | None = None
        self._goal: int | None = None
        self._rng = np.random.default_rng(self.controller_seed)

    def emission_evidence(
        self,
        frame: np.ndarray,
    ) -> tuple[jax.Array, jax.Array]:
        embedding = (np.asarray(frame, dtype=np.uint8).reshape(1, -1) / 255.0).astype(np.float32)
        return _emission_evidence(
            jnp.asarray(embedding),
            self._centroids_device,
            self._centroid_norms_device,
            self._soft_beta_device,
        )

    def goal_summary(
        self,
        frame: np.ndarray,
        *,
        top_k: int,
    ) -> tuple[np.ndarray, int]:
        evidence, _ = self.emission_evidence(frame)
        hard_embedding = np.asarray(frame, dtype=np.uint8).astype(np.float32).reshape(1, -1) / np.float32(255.0)
        hard = _hard_emission(
            jnp.asarray(hard_embedding),
            self._centroids_device,
            self._centroid_norms_device,
        )
        evidence_host = np.asarray(evidence, dtype=np.float64)
        emissions = np.argpartition(evidence_host, -top_k)[-top_k:]
        emissions = emissions[np.argsort(evidence_host[emissions])[::-1]].astype(np.int64, copy=False)
        emissions = emissions[evidence_host[emissions] > 0.0]
        hard_id = int(np.asarray(hard))
        if emissions.size == 0:
            emissions = np.asarray([hard_id], dtype=np.int64)
        return emissions, hard_id

    def incoming_support(self, states: np.ndarray) -> np.ndarray:
        with jax.enable_x64():
            support = _incoming_support(
                self._probs_device,
                jnp.asarray(states, dtype=jnp.int32),
            )
        return np.asarray(support, dtype=np.float64)

    def reset_goal_set(
        self,
        goals: np.ndarray,
        *,
        stop_states: np.ndarray,
        evidence_stop_mass: float,
    ) -> None:
        goal_ids = np.unique(np.asarray(goals, dtype=np.int64))
        stop_ids = np.unique(np.asarray(stop_states, dtype=np.int64))
        if goal_ids.size == 0 or stop_ids.size == 0:
            raise ValueError("goal and stop state sets must be non-empty")
        n_states = self._goal_mask.size
        if np.any((goal_ids < 0) | (goal_ids >= n_states)):
            raise ValueError("goal state is outside the state space")
        if np.any((stop_ids < 0) | (stop_ids >= n_states)):
            raise ValueError("stop state is outside the state space")

        self._goal = int(goal_ids[0])
        self._alpha_device = None
        self._goal_mask.fill(False)
        self._goal_mask[goal_ids] = True
        self._stop_mask.fill(False)
        self._stop_mask[stop_ids] = True
        self._goal_mask_device = jax.device_put(self._goal_mask)
        self._stop_mask_device = jax.device_put(self._stop_mask)
        self.evidence_stop_mass = float(evidence_stop_mass)
        self._rng = np.random.default_rng(self.controller_seed)

        key = tuple(int(goal) for goal in goal_ids)
        cached = self._value_cache.get(key)
        if cached is None:
            with jax.enable_x64():
                action_values, _ = _solve_value_iteration(
                    self._probs_device,
                    self._available_device,
                    self._discounts_device,
                    self._goal_mask_device,
                    jnp.asarray(self.max_iterations, dtype=jnp.int32),
                    jnp.asarray(self.tolerance, dtype=jnp.float64),
                )
                reachable = jnp.max(action_values, axis=0) > 0.0
                action_values.block_until_ready()
            cached = action_values, reachable
            self._value_cache[key] = cached
        self._action_values_device, self._reachable_device = cached

    def observe(
        self,
        frame: np.ndarray,
        previous_action: int | None,
    ) -> None:
        evidence, _ = self.emission_evidence(frame)
        likelihood = _state_likelihood(
            evidence,
            self._state_emissions_device,
        )
        with jax.enable_x64():
            likelihood64 = likelihood.astype(jnp.float64)
            if self._alpha_device is None or previous_action is None:
                self._alpha_device = likelihood64 / jnp.maximum(
                    likelihood64.sum(),
                    jnp.finfo(likelihood64.dtype).tiny,
                )
            else:
                if not 0 <= previous_action < self.n_actions:
                    raise ValueError("previous action is outside the action space")
                self._alpha_device = _filter_step(
                    self._probs_device,
                    self._alpha_device,
                    likelihood64,
                    jnp.asarray(previous_action, dtype=jnp.int32),
                )

    def plan_action(self) -> NavigationDecision:
        if self._goal is None:
            raise RuntimeError("goal set is unavailable")
        if self._alpha_device is None:
            raise RuntimeError("cannot plan before observing a frame")
        with jax.enable_x64():
            summary = _plan_summary(
                self._alpha_device,
                self._action_values_device,
                self._reachable_device,
                self._goal_mask_device,
                self._stop_mask_device,
                popcode_k=self.cfg.popcode_k,
            )
        current_id = int(np.asarray(summary[0]))
        goal_value = float(np.asarray(summary[1]))
        evidence_value = float(np.asarray(summary[2]))
        score_values = np.asarray(summary[3], dtype=np.float64)
        voters = np.asarray(summary[4], dtype=np.int64)

        if goal_value >= self.stop_mass and (
            goal_value >= self.strong_stop_mass or evidence_value >= self.evidence_stop_mass
        ):
            return NavigationDecision(
                None,
                current_id,
                self._goal,
                True,
                "goal context and evidence belief masses reached thresholds",
                np.asarray([current_id], dtype=np.int64),
                [current_id],
            )
        if not bool(np.asarray(jnp.any(self._reachable_device))):
            return NavigationDecision(
                None,
                current_id,
                self._goal,
                False,
                "goal set is unreachable on the planning graph",
                np.empty(0, dtype=np.int64),
                [],
            )
        peak = float(score_values.max())
        if peak <= 0.0:
            return NavigationDecision(
                None,
                current_id,
                self._goal,
                False,
                "goal set has zero discounted reachability",
                np.empty(0, dtype=np.int64),
                [],
            )
        candidates = np.flatnonzero(
            np.isclose(
                score_values,
                peak,
                rtol=0.0,
                atol=self.tolerance,
            )
        )
        action = int(np.asarray(self._rng.choice(candidates)))
        return NavigationDecision(
            action,
            current_id,
            self._goal,
            False,
            "belief-weighted structural-cost reachability values",
            np.empty(0, dtype=np.int64),
            [int(value) for value in voters],
        )


def _transition_supported_goals(
    controller: DeviceController,
    sampled_goals: np.ndarray,
    *,
    min_count: int,
    min_fraction_of_max: float,
) -> np.ndarray:
    goals = np.unique(np.asarray(sampled_goals, dtype=np.int64))
    starts = np.concatenate(([0], np.cumsum(controller.model.n_clones, dtype=np.int64)))
    emission = int(np.searchsorted(starts, int(goals[0]), side="right") - 1)
    siblings = np.arange(
        starts[emission],
        starts[emission + 1],
        dtype=np.int64,
    )
    counts = np.asarray(
        controller.model.state_counts[siblings],
        dtype=np.int64,
    )
    if int(counts.max()) >= min_count:
        return goals
    incoming = controller.incoming_support(siblings)
    peak = float(incoming.max())
    if peak <= 0.0:
        return siblings
    supported = siblings[incoming >= min_fraction_of_max * peak]
    return supported if supported.size else siblings


class PixelKmeansPlanner:
    def __init__(
        self,
        planner: PixelKmeansCscgModel,
        *,
        evaluation_soft_beta: float,
        goal_evidence_top_k: int,
        low_support_count: int,
        low_support_evidence_stop_mass: float,
        max_iterations: int,
        discount: float,
        evidence_stop_mass: float,
        strong_stop_mass: float,
        tolerance: float,
        controller_seed: int,
    ) -> None:
        self.planner = planner
        self.evaluation_soft_beta = float(evaluation_soft_beta)
        self.goal_evidence_top_k = int(goal_evidence_top_k)
        self.low_support_count = int(low_support_count)
        self.low_support_evidence_stop_mass = float(low_support_evidence_stop_mass)
        self.max_iterations = int(max_iterations)
        self.discount = float(discount)
        self.evidence_stop_mass = float(evidence_stop_mass)
        self.strong_stop_mass = float(strong_stop_mass)
        self.tolerance = float(tolerance)
        self.controller_seed = int(controller_seed)
        self._controller: DeviceController | None = None

    def load(self, path: str | Path) -> None:
        self.planner.load(path)
        self._controller = None

    def _fallback_goals(
        self, controller: DeviceController, starts: np.ndarray, evidence_emissions: np.ndarray
    ) -> np.ndarray:
        model = controller.model
        emission_counts = np.asarray(
            [model.state_counts[starts[emission] : starts[emission + 1]].sum() for emission in evidence_emissions],
            dtype=np.int64,
        )
        supported = np.flatnonzero(emission_counts >= self.planner.goal_min_count)
        emissions = (
            evidence_emissions[supported[:1]]
            if supported.size
            else evidence_emissions[emission_counts == emission_counts.max()]
        )
        goal_sets = [
            _transition_supported_goals(
                controller,
                _supported_goal_clones(
                    model,
                    int(emission),
                    min_count=self.planner.goal_min_count,
                    min_fraction_of_max=self.planner.goal_min_fraction_of_max,
                ),
                min_count=self.planner.goal_min_count,
                min_fraction_of_max=self.planner.goal_min_fraction_of_max,
            )
            for emission in emissions
        ]
        return np.unique(np.concatenate(goal_sets))

    def reset(self, prompt: Any) -> None:
        model = self.planner._require_model()
        if self._controller is None:
            nav_config = replace(self.planner._nav_config(), soft_beta=self.evaluation_soft_beta)
            self._controller = DeviceController(
                model,
                nav_config,
                stop_mass=self.planner.goal_stop_mass,
                max_iterations=self.max_iterations,
                discount=self.discount,
                evidence_stop_mass=self.evidence_stop_mass,
                strong_stop_mass=self.strong_stop_mass,
                tolerance=self.tolerance,
                controller_seed=self.controller_seed,
            )
        controller = self._controller
        starts = np.concatenate(([0], np.cumsum(model.n_clones, dtype=np.int64)))
        evidence_emissions, original_emission = controller.goal_summary(
            np.asarray(prompt.goal_obs, dtype=np.uint8), top_k=min(self.goal_evidence_top_k, len(model.n_clones))
        )
        original_goals = _supported_goal_clones(
            model,
            original_emission,
            min_count=self.planner.goal_min_count,
            min_fraction_of_max=self.planner.goal_min_fraction_of_max,
        )
        original_counts = model.state_counts[starts[original_emission] : starts[original_emission + 1]]
        stop_states = np.concatenate(
            [
                np.arange(starts[int(emission)], starts[int(emission) + 1], dtype=np.int64)
                for emission in evidence_emissions
            ]
        )
        goals = (
            original_goals
            if int(original_counts.max()) >= self.planner.goal_min_count
            else self._fallback_goals(controller, starts, evidence_emissions)
        )
        goal_emissions = np.unique(np.searchsorted(starts, goals, side="right") - 1)
        max_support = max(
            (
                int(model.state_counts[starts[int(emission)] : starts[int(emission) + 1]].sum())
                for emission in goal_emissions
            )
        )
        evidence_stop_mass = (
            self.low_support_evidence_stop_mass if max_support <= self.low_support_count else self.evidence_stop_mass
        )
        controller.reset_goal_set(goals, stop_states=stop_states, evidence_stop_mass=evidence_stop_mass)
        self.planner._controller = None
        self.planner._goal = int(goals[0])
        self.planner._last_action = None

    def act(self, packet: ObsPacket) -> int:
        if self._controller is None:
            raise RuntimeError("reset must be called before act")
        previous_action = None if packet.t == 0 else self.planner._last_action
        self._controller.observe(packet.rgb, previous_action)
        decision = self._controller.plan_action()
        if decision.reached or decision.action is None:
            self.planner._last_action = None
            return STOP
        self.planner._last_action = decision.action
        return decision.action


def build_model_factory(
    run: Any,
    train: Any,
    model_params: Mapping[str, Any],
) -> Any:
    del run, train
    params = dict(model_params)
    required_budget = params.pop("clone_total_budget", None)
    if required_budget is None:
        raise ValueError("model.clone_total_budget is required")
    clone_total_budget = int(required_budget)
    evidence_top_k = int(params.pop("evidence_top_k", 8))
    shrink = ShrinkConfig(
        steps=int(params.pop("shrink_steps", 100)),
        learning_rate=float(params.pop("shrink_learning_rate", 0.1)),
        usage_reg=float(params.pop("shrink_usage_reg", 0.1)),
    )
    usage_frames_per_walk = int(params.pop("usage_frames_per_walk", 128))
    goal_min_count = int(params.pop("goal_min_count", 10))
    goal_min_fraction = float(params.pop("goal_min_fraction_of_max", 0.25))
    goal_stop_mass = float(params.pop("goal_stop_mass", 0.02))
    evaluation_soft_beta = float(params.pop("evaluation_soft_beta", 400.0))
    goal_evidence_top_k = int(params.pop("goal_evidence_top_k", 8))
    low_support_count = int(params.pop("goal_low_support_count", 32))
    low_support_evidence_stop_mass = float(params.pop("goal_low_support_evidence_stop_mass", 0.99))
    evidence_stop_mass = float(params.pop("goal_evidence_stop_mass", 0.997))
    strong_stop_mass = float(params.pop("goal_strong_stop_mass", 0.15))
    max_iterations = int(params.pop("vi_max_iterations", 800))
    discount = float(params.pop("vi_discount", 0.995))
    tolerance = float(params.pop("vi_tolerance", 1e-6))
    controller_seed = int(params.pop("vi_controller_seed", 0))
    try:
        config = CscgNavModelConfig(**params)
    except TypeError as exc:
        valid = ", ".join(field.name for field in fields(CscgNavModelConfig))
        raise ValueError(f"invalid CSCG parameters ({exc}); stock keys: {valid}") from exc

    def factory(_dynamics: Any) -> PixelKmeansPlanner:
        planner = PixelKmeansCscgModel(
            config,
            clone_total_budget=clone_total_budget,
            evidence_top_k=evidence_top_k,
            goal_min_count=goal_min_count,
            goal_min_fraction_of_max=goal_min_fraction,
            goal_stop_mass=goal_stop_mass,
            shrink=shrink,
            usage_frames_per_walk=usage_frames_per_walk,
        )
        return PixelKmeansPlanner(
            planner,
            evaluation_soft_beta=evaluation_soft_beta,
            goal_evidence_top_k=goal_evidence_top_k,
            low_support_count=low_support_count,
            low_support_evidence_stop_mass=(low_support_evidence_stop_mass),
            max_iterations=max_iterations,
            discount=discount,
            evidence_stop_mass=evidence_stop_mass,
            strong_stop_mass=strong_stop_mass,
            tolerance=tolerance,
            controller_seed=controller_seed,
        )

    return factory
