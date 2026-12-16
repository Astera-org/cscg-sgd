"""Reproduce the float64 EG failure and matched one-step comparison in Appendix C."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from small_room import CHUNK, STEPS, eg_update, prepare_problem


def compare_steps(probabilities, gradient, support, rate):
    """Compare normalized log probabilities at the same state and gradient."""
    from scipy.special import logsumexp

    logp = np.log(np.where(support, probabilities, 1.0))
    g = np.where(support, gradient, 0.0)
    z = np.where(support, logp - rate * g, -np.inf)
    eg_change = z - logsumexp(z, axis=-1, keepdims=True) - logp

    gbar = (probabilities * g).sum(-1, keepdims=True)
    u = 2 * np.sqrt(probabilities)
    u_new = u - rate * (u / 2) * (g - gbar)
    q = u_new ** 2 / (u_new ** 2).sum(-1, keepdims=True)
    sqrt_change = np.log(np.where(support, q, 1.0)) - logp

    a, row, col = np.unravel_index(np.argmax(np.abs(rate * g)), g.shape)
    others = support[a, row].copy()
    others[col] = False
    result = {"transition": [int(a), int(row), int(col)],
              "gradient": float(g[a, row, col]),
              "unnormalized_log_weight_step": float(-rate * g[a, row, col])}
    for name, change in (("eg", eg_change), ("sqrt", sqrt_change)):
        result[name] = {"spiked_entry_log_probability_change": float(change[a, row, col]),
                        "other_row_entries_min_change": float(change[a, row, others].min()),
                        "table_max_abs_change": float(np.abs(change[support]).max())}
    return result


def diagnose():
    import jax
    import jax.numpy as jnp
    import optax

    obs, acts, _, sup, _, initial, starts, nll = prepare_problem(0)
    support = np.asarray(sup)
    theta = jnp.where(sup, jnp.log(initial + 1e-30), 0.0)
    obs, acts = jnp.asarray(obs), jnp.asarray(acts)
    schedule = optax.cosine_decay_schedule(300, STEPS)

    @jax.jit
    def step(theta, start, i):
        probabilities = jax.nn.softmax(jnp.where(sup, theta, -1e30), axis=-1) * sup
        idx = start[:, None] + jnp.arange(CHUNK + 1)[None]
        gradient = jax.grad(lambda T: nll(T, obs[idx], acts[idx[:, :-1]]))(probabilities)
        return eg_update(theta, gradient, sup, schedule(i)), probabilities, gradient

    report = {"seed": 0, "initial_rate": 300, "precision": "float64", "backend": jax.default_backend(),
              "cosine_horizon": STEPS, "history": []}
    for i in range(50):
        updated, probabilities, gradient = step(theta, jnp.asarray(starts[i]), i)
        P, g = np.asarray(probabilities), np.asarray(gradient)
        rate = float(schedule(i))
        finite = bool(np.isfinite(g[support]).all())
        record = {"update": i + 1, "rate": rate,
                  "zero_probabilities_before_update": int(((P == 0) & support).sum()),
                  "gradient_finite": finite,
                  "parameters_finite_after_update": bool(np.isfinite(np.asarray(updated)).all())}
        if finite:
            record["max_abs_unnormalized_log_weight_step"] = float(np.abs(rate * g[support]).max())
            if "spike" not in report and record["max_abs_unnormalized_log_weight_step"] > 1e4:
                report["spike"] = {"update": i + 1, **compare_steps(P, g, support, rate)}
        report["history"].append(record)
        if not record["parameters_finite_after_update"]:
            report["first_nonfinite_update"] = i + 1
            break
        theta = updated
    return report


def verify(report):
    """Check the reported trace, with tolerances matching the rounded manuscript values."""
    spike = report["spike"]
    assert spike["update"] == 42
    assert report["first_nonfinite_update"] == 45
    assert report["history"][-1]["zero_probabilities_before_update"] > 0
    assert not report["history"][-1]["gradient_finite"]
    assert max(r["max_abs_unnormalized_log_weight_step"] for r in report["history"][:41]) < 100
    np.testing.assert_allclose(spike["gradient"], -350, rtol=0.01)
    np.testing.assert_allclose(spike["unnormalized_log_weight_step"], 1.05e5, rtol=0.01)
    for method in ("eg", "sqrt"):
        np.testing.assert_allclose(spike[method]["spiked_entry_log_probability_change"], 16.6, atol=0.05)
    np.testing.assert_allclose(spike["eg"]["other_row_entries_min_change"], -1.05e5, rtol=0.01)
    np.testing.assert_allclose(spike["sqrt"]["other_row_entries_min_change"], -6.0, atol=0.05)
    np.testing.assert_allclose(spike["sqrt"]["table_max_abs_change"], 17.3, atol=0.05)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    report = diagnose()
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload)
    else:
        print(payload, end="")
    verify(report)


if __name__ == "__main__":
    main()
