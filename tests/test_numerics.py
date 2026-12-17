"""Regression tests for float32 gradients in the CSCG-SGD learner."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from algorithms.cscg.cscg_sgd import (
    _T_FLOOR,
    CscgSgdConfig,
    _cut_unreachable,
    _floor_u,
    _make_soft_chunk_loss,
    cscg_sgd,
    transition_matrix_from_u,
)
from algorithms.cscg.cscg_shared import eval_bps


def test_unreachable_states_do_not_overflow_the_gradient():
    """Unreachable states collect a cotangent that grows ~1/p per step.

    States {2, 3} are unreachable from {0, 1} but the evidence favors them 1000:1, so their cotangent
    grows ~1e3 per step backward and passes float32's range within 13 steps. The gradient must stay
    finite and equal the gradient of the model with the unreachable states removed.
    """
    steps = 40
    block = np.asarray([[0.6, 0.4], [0.3, 0.7]], np.float32)
    transition = np.zeros((1, 4, 4), np.float32)
    transition[0, :2, :2] = block
    transition[0, 2:, 2:] = block
    actions = jnp.zeros(steps + 1, jnp.int32)
    rng = np.random.default_rng(0)
    evidence = np.tile(np.asarray([1e-3, 1e-3, 1.0, 1.0], np.float32), (steps + 1, 1))
    evidence[1:, :2] *= rng.uniform(0.5, 1.5, (steps, 2)).astype(np.float32)
    evidence[0] = [0.5, 0.5, 0.0, 0.0]
    full = _make_soft_chunk_loss(np.ones(4, np.int32), 1, steps, 1, 0.0, False)
    reduced = _make_soft_chunk_loss(np.ones(2, np.int32), 1, steps, 1, 0.0, False)

    def grad(kernel, matrix, ev):
        return np.asarray(jax.grad(lambda m: kernel(m, jnp.asarray([0]), jnp.asarray(ev), actions)[0])(matrix))

    g_full = grad(full, jnp.asarray(transition), evidence)
    g_reduced = grad(reduced, jnp.asarray(transition[:, :2, :2]), evidence[:, :2])
    assert np.isfinite(g_full).all()
    np.testing.assert_allclose(g_full[:, :2, :2], g_reduced, rtol=1e-5, atol=1e-7)


def test_cut_unreachable_zeroes_mass_below_float32_smallest_normal():
    """GPU keeps float32 numbers below 1.2e-38 (CPU rounds them to 0); their ~1/pred cotangent overflows.

    Measured on an H200 with ``pred > 0`` as the test: starting mass 1e-41 on the states above gave an
    inf gradient and 1e-44 gave NaN. The cut must treat such mass as 0 in the value and the gradient.
    """
    tiny = np.finfo(np.float32).tiny
    pred = jnp.asarray(np.asarray([0.0, 1e-44, 1e-39, tiny, 0.5], np.float32))
    value, grad = jax.value_and_grad(lambda x: jnp.sum(_cut_unreachable(x)))(pred)
    np.testing.assert_array_equal(
        np.asarray(_cut_unreachable(pred)), np.asarray([0.0, 0.0, 0.0, tiny, 0.5], np.float32)
    )
    np.testing.assert_array_equal(np.asarray(grad), [0.0, 0.0, 0.0, 1.0, 1.0])
    assert float(value) == pytest.approx(0.5)


def test_floor_u_lifts_underflowed_dirichlet_draws_and_leaves_the_rest():
    """Small-concentration Dirichlet draws underflow in float32; the floor lifts them to ~1e-30 of their row."""
    support = jnp.asarray(np.random.default_rng(0).random((2, 64, 64)) < 0.5)
    k_row = 2.5 / jnp.sum(support.astype(jnp.float32), axis=-1, keepdims=True)
    gamma = jax.random.gamma(jax.random.PRNGKey(0), jnp.broadcast_to(k_row, support.shape), dtype=jnp.float32)
    u_raw = jnp.sqrt(gamma)
    u = _floor_u(u_raw, support)
    T_raw = np.asarray(transition_matrix_from_u(u_raw, support))
    T_init = np.asarray(transition_matrix_from_u(u, support))
    on = np.asarray(support)
    assert T_raw[on].min() < 1e-30  # the underflowing draw this test is about
    assert T_init[on].min() >= 0.99 * _T_FLOOR
    np.testing.assert_allclose(T_init.sum(-1), 1.0, rtol=1e-6)
    large = np.asarray(T_raw > 1e-3)
    np.testing.assert_array_equal(np.asarray(u)[large], np.asarray(u_raw)[large])  # large entries bit-identical


def test_floor_u_keeps_sign_and_support():
    """Training can drive a supported u to ~0 (T ~ 1e-42, then -2/u ~ 1e21 overflows Adam); the floor lifts it."""
    support = jnp.asarray([[[True, True, True, False]]])
    u = jnp.asarray([[[0.0, -1e-21, 1.0, 0.0]]], jnp.float32)
    floored = np.asarray(_floor_u(u, support))
    T = np.asarray(transition_matrix_from_u(jnp.asarray(floored), support))
    assert floored[0, 0, 0] > 0 and floored[0, 0, 1] < 0 and floored[0, 0, 2] == 1.0
    assert T[0, 0, :3].min() >= 0.99 * _T_FLOOR
    assert T[0, 0, 3] == 0.0


def test_training_keeps_supported_transitions_above_the_floor():
    """A deterministic walk with one rare transition, at a high learning rate: no supported T entry falls below the floor."""
    rng = np.random.default_rng(0)
    obs = np.tile(np.arange(4, dtype=np.int32), 200)
    obs[rng.choice(obs.size, 4, replace=False)] = 0
    config = CscgSgdConfig(
        n_clones=2,
        n_steps=60,
        learning_rate=1.0,
        batch_size=8,
        chunk_len=16,
        data_parallel=False,
        compute_usage=False,
        verbose_every=0,
    )
    result = cscg_sgd(obs, np.zeros(obs.size, np.int32), config, n_actions=1, n_observations=4)
    T = np.asarray(result.T)
    assert np.isfinite(T).all()
    support = np.asarray(result.transition_support).astype(bool)
    assert T[support].min() >= 0.99 * _T_FLOOR
    assert not np.asarray(result.u)[~support].any()


def test_floor_costs_an_exact_model_no_loss():
    """A 4-color cycle with an exact T has loss 0; the floored T (dense support, 128 states) still does."""
    n_per, n = 32, 128
    T = np.zeros((1, n, n), np.float32)
    idx = np.arange(n)
    T[0, idx, (idx + n_per) % n] = 1.0
    support = jnp.ones((1, n, n), bool)
    T_floored = transition_matrix_from_u(_floor_u(jnp.sqrt(jnp.asarray(T)), support), support)
    obs = np.tile(np.arange(4, dtype=np.int32), 64)
    n_clones = np.full(4, n_per, np.int32)
    bps = np.asarray(eval_bps(T_floored, obs, np.zeros(obs.size, np.int32), n_clones=n_clones, num_splits=1))
    assert float(np.asarray(T_floored).min()) > 0.0
    assert float(bps[1:].max()) == 0.0


def test_small_init_tau_trains_without_nan():
    """init_tau=0.01 with 2 clones: every Gamma draw of a row can underflow to 0; the start is rescaled, so no NaN."""
    obs = np.zeros(200, np.int32)
    for seed in range(20):
        config = CscgSgdConfig(
            n_clones=2,
            n_steps=3,
            init_tau=0.01,
            seed=seed,
            batch_size=4,
            chunk_len=8,
            data_parallel=False,
            compute_usage=False,
            verbose_every=0,
        )
        result = cscg_sgd(obs, np.zeros(obs.size, np.int32), config, n_actions=1, n_observations=1)
        assert np.isfinite(np.asarray(result.T)).all()


def test_warm_start_with_tiny_entry_trains_without_nan():
    """A warm-start entry of 1.2e-19 that the data uses gives a gradient Adam cannot square; the start is floored."""
    obs = np.tile(np.array([0, 1], np.int32), 50)
    initial_u = np.array([[[1.0, 1.2e-19], [1.2e-19, 1.0]]], np.float32)
    config = CscgSgdConfig(
        n_clones=1,
        n_steps=5,
        batch_size=1,
        chunk_len=1,
        sparse_transition_support=False,
        data_parallel=False,
        compute_usage=False,
        verbose_every=0,
    )
    result = cscg_sgd(obs, np.zeros(obs.size, np.int32), config, n_actions=1, n_observations=2, initial_u=initial_u)
    assert np.isfinite(np.asarray(result.T)).all()
