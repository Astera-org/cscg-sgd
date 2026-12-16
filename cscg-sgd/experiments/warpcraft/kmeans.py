from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

_PREC = jax.lax.Precision.HIGHEST

_SHARD_MEM_FRACTION = 0.25  # shard once embeddings exceed this fraction of one device's memory; the

_SHARD_MIN_BYTES = 6 * 1000**3  # fallback when device memory is unknown: ~6 GB fits a typical GPU.


def _device_memory_bytes() -> int | None:
    """Best-effort total memory of the default JAX device in bytes, or None if unknown (CPU/unsupported)."""
    try:
        stats = jax.local_devices()[0].memory_stats()  # type: ignore[attr-defined]  # GPU/TPU only; not in stubs
    except Exception:
        return None
    limit = stats.get("bytes_limit") if stats else None
    return int(limit) if limit else None


def _gpu_count() -> int:
    """Number of local GPU devices. Counts GPU-platform devices specifically rather than calling
    jax.device_count(), which can report the CPU device alongside a single GPU (cpu + cuda0 = 2) and so
    wrongly trip a 'more than one device' check."""
    return sum(1 for d in jax.local_devices() if d.platform == "gpu")


def _should_shard(embeddings: np.ndarray | jax.Array) -> bool:
    """Row-shard only when it pays AND is needed: more than one GPU, and embeddings too big to fit one
    comfortably. The cutoff tracks the device's real memory when reported (so a 4M-point input at high FOV
    resolution shards on a small GPU), falling back to a fixed byte threshold when memory is unknown."""
    if _gpu_count() <= 1:
        return False
    limit = _device_memory_bytes()
    budget = int(limit * _SHARD_MEM_FRACTION) if limit is not None else _SHARD_MIN_BYTES
    return embeddings.nbytes > budget


_cpu_backend_warned = False


def _warn_if_cpu_backend() -> None:
    """Warn once per process if JAX sees no GPU/TPU: k-means at benchmark scale on the CPU backend is
    correct but very slow, and a missing accelerator is usually an unintended environment problem."""
    global _cpu_backend_warned
    if not _cpu_backend_warned and jax.default_backend() == "cpu":
        _cpu_backend_warned = True
        warnings.warn(
            "k-means is running on JAX's CPU backend (no GPU/TPU visible to JAX). This is correct but very "
            "slow at scale; if a GPU was expected, check the JAX/CUDA install and device visibility.",
            RuntimeWarning,
            stacklevel=2,
        )


def _row_rep_shardings() -> tuple[jax.sharding.NamedSharding, jax.sharding.NamedSharding]:
    """(rows sharded over all local devices, fully replicated) shardings over a 1-D device mesh."""
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ("d",))
    return (
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("d", None)),
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
    )


@jax.jit
def _nearest_centroid(embeddings: jax.Array, centroids: jax.Array) -> jax.Array:
    # argmin_k ||x - c_k||^2 == argmin_k (||c_k||^2 - 2 x . c_k); the ||x||^2
    # term is constant in k and dropped. Never forms the (n, k, d) tensor.
    c2 = jnp.sum(centroids**2, axis=1)
    score = -2.0 * jnp.matmul(embeddings, centroids.T, precision=_PREC) + c2[None, :]
    return jnp.argmin(score, axis=1)


@dataclass(frozen=True)
class KMeansResult:
    """Result of a k-means fit. The fitted model is `centroids`; the rest describes the run."""

    centroids: np.ndarray
    """Cluster centroids of shape (k, d), in JAX's default float dtype (float32 unless x64 is enabled)."""
    counts: np.ndarray
    """Points assigned to each centroid under the final assignment, int64 of shape (k,)."""
    inertia_trace: np.ndarray
    """Total squared distance from each point to its assigned centroid, with
    assignments from the start of each iteration and centroids from its update,
    evaluated before any empty-cluster reseed; float64 of shape (n_iter,)."""
    n_iter: int
    """Number of Lloyd iterations actually run (<= the max_iters budget)."""
    converged: bool
    """True if assignments stopped changing before the iteration budget ran out."""


@jax.jit
def _sq_dist_to(embeddings: jax.Array, centroid: jax.Array) -> jax.Array:
    diff = embeddings - centroid[None, :]
    return jnp.sum(diff * diff, axis=1)


def _kmeans_pp_init(embeddings: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Draw k centroids from `embeddings` with k-means++ weighting.

    Each draw is weighted by squared distance to the nearest centroid so far,
    so the draws are sequential (each depends on the running min-distance) and
    the seed loop stays on the host; only the per-seed distance pass is
    offloaded.

    Args:
        embeddings: Points to seed from, shape (n, d).
        k: Number of centroids to draw.
        rng: Host generator; the sole source of randomness.

    Returns:
        centroids with the same dtype as `embeddings`, shape (k, d).
    """
    n, d = embeddings.shape
    emb_j = jnp.asarray(embeddings)
    centroids = np.empty((k, d), dtype=embeddings.dtype)
    centroids[0] = embeddings[int(rng.integers(0, n))]
    min_d2 = np.asarray(_sq_dist_to(emb_j, jnp.asarray(centroids[0])))
    for i in range(1, k):
        total = float(min_d2.sum())
        if total <= 1e-12:
            # All remaining points coincide with an existing centroid (fewer
            # distinct points than k); fall back to a uniform draw.
            centroids[i] = embeddings[int(rng.integers(0, n))]
        else:
            centroids[i] = embeddings[int(rng.choice(n, p=min_d2 / total))]
        min_d2 = np.minimum(min_d2, np.asarray(_sq_dist_to(emb_j, jnp.asarray(centroids[i]))))
    return centroids


@jax.jit
def _lloyd_step(embeddings: jax.Array, centroids: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """One Lloyd iteration on device: assign points, then recompute centroid means.

    One-hot @ embeddings gives per-cluster sums via a matmul (deterministic at
    HIGHEST precision); counts via integer segment_sum (exact, order-free).
    Empty clusters keep their old centroid; the host reseeds them.

    Returns:
        labels: assigned centroid indices under the incoming centroids, shape (n,).
        new_centroids: per-cluster means, shape (k, d).
        counts: points per cluster under `labels`, shape (k,).
        inertia: sum of ||x - new_centroids[labels]||^2, scalar.
    """
    labels = _nearest_centroid(embeddings, centroids)

    n, k = embeddings.shape[0], centroids.shape[0]
    onehot = (labels[:, None] == jnp.arange(k)[None, :]).astype(embeddings.dtype)
    sums = jnp.matmul(onehot.T, embeddings, precision=_PREC)
    counts = jax.ops.segment_sum(jnp.ones(n, dtype=jnp.int32), labels, num_segments=k)
    safe = jnp.maximum(counts, 1)[:, None].astype(embeddings.dtype)
    new_centroids = jnp.where(counts[:, None] == 0, centroids, sums / safe)

    diff = embeddings - new_centroids[labels]
    inertia = jnp.sum(diff * diff)
    return labels, new_centroids, counts, inertia


def _lloyd_loop(
    emb_j: jax.Array,
    cent_j: jax.Array,
    n: int,
    k: int,
    *,
    max_iters: int,
    tol: float,
    rng: np.random.Generator,
    reseed_fetch: Callable[[np.ndarray], np.ndarray],
) -> KMeansResult:
    """Shared Lloyd loop for the host- and device-entry k-means front ends.

    ``emb_j`` is the (possibly row-sharded) embeddings on device; ``cent_j`` the
    replicated initial centroids. ``reseed_fetch(idx)`` returns the embedding rows at
    ``idx`` (a host slice for :func:`kmeans`, a device slice for :func:`kmeans_device`)
    to reseed empty clusters. The jit kernels and host control flow are identical
    regardless of where the caller's input lived, so the two front ends return
    bit-identical results for the same rng and input values.
    """
    prev: np.ndarray | None = None
    inertia_trace: list[float] = []
    converged = False
    for _ in range(max_iters):
        labels_j, new_cent_j, counts_j, inertia_j = _lloyd_step(emb_j, cent_j)
        labels = np.asarray(labels_j)[:n]  # drop the <= n_dev-1 padding rows (no-op when not sharded)
        inertia_trace.append(float(inertia_j))
        # Converge on exact label stability or negligible relative centroid movement, but
        # never on the first iteration (prev is None) — that would pre-empt the empty-cluster
        # reseed below when k-means++ happens to seed exactly at the cluster means (shift 0).
        shift = float(jnp.linalg.norm(new_cent_j - cent_j)) / (float(jnp.linalg.norm(cent_j)) + 1e-12)
        if prev is not None and (np.array_equal(labels, prev) or shift <= tol):
            cent_j = new_cent_j
            converged = True
            break
        empty = np.flatnonzero(np.asarray(counts_j) == 0)
        if empty.size:
            reseed = reseed_fetch(rng.integers(0, n, size=empty.size))
            new_cent_j = new_cent_j.at[jnp.asarray(empty)].set(jnp.asarray(reseed))
        cent_j = new_cent_j
        prev = labels
    # Counts always reflect the centroids we return: one assignment pass over the
    # final model collapses the converged and budget-exhausted cases into one.
    final_labels = np.asarray(_nearest_centroid(emb_j, cent_j))[:n]
    counts = np.bincount(final_labels, minlength=k).astype(np.int64)
    return KMeansResult(
        centroids=np.asarray(cent_j),
        counts=counts,
        inertia_trace=np.asarray(inertia_trace),
        n_iter=len(inertia_trace),
        converged=converged,
    )


def kmeans_device(
    embeddings: jax.Array,
    k: int,
    *,
    max_iters: int = 300,
    tol: float = 1e-4,
    seed_sample: int = 50_000,
    rng: np.random.Generator,
) -> KMeansResult:
    """Device-resident twin of :func:`kmeans`: the ``(n, d)`` embeddings stay on the GPU.

    Numerically identical to :func:`kmeans` — same k-means++ seeding, same jit Lloyd
    kernels, same reseed draws — it just never materializes the full corpus on the host.
    Only the ``<= seed_sample`` k-means++ seed rows (plus per-iteration labels and any
    empty-cluster reseed rows) touch the host; the full embeddings, *including the
    row-shard pad across GPUs*, are prepared with on-device ops. Returns bit-identical
    results to :func:`kmeans` for the same rng and input values.

    Use when the embeddings were produced on the GPU (e.g. a fused collect-and-embed
    pass) to skip the device->host->device round trip of the whole corpus.

    Args:
        embeddings: Points to cluster, a JAX array of shape (n, d) already on device.
        k: Number of clusters; must satisfy 1 <= k <= n.
        max_iters, tol, seed_sample, rng: as in :func:`kmeans`.
    """
    n = int(embeddings.shape[0])
    if not 1 <= k <= n:
        raise ValueError(f"k must satisfy 1 <= k <= n, got k={k}, n={n}.")
    _warn_if_cpu_backend()
    # Seed k-means++ from a subsample; only these <= seed_sample rows reach the host.
    seed_idx = np.arange(n) if n <= seed_sample else rng.choice(n, size=seed_sample, replace=False)
    seed_emb = np.asarray(embeddings[jnp.asarray(seed_idx)])
    centroids0 = _kmeans_pp_init(seed_emb, k, rng)
    if _should_shard(embeddings):
        # Pad rows up to a multiple of n_dev and row-shard — all on device, so the
        # corpus never round-trips to host (the refinement over a host np.concatenate pad).
        row, rep = _row_rep_shardings()
        pad = (-n) % jax.device_count()
        emb_pad = jnp.concatenate([embeddings, embeddings[:pad]], axis=0) if pad else embeddings
        emb_j = jax.device_put(emb_pad, row)
        cent_j = jax.device_put(jnp.asarray(centroids0), rep)
    else:
        emb_j = embeddings
        cent_j = jnp.asarray(centroids0)
    return _lloyd_loop(
        emb_j,
        cent_j,
        n,
        k,
        max_iters=max_iters,
        tol=tol,
        rng=rng,
        reseed_fetch=lambda idx: np.asarray(embeddings[jnp.asarray(idx)]),
    )
