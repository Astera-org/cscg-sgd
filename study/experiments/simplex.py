"""Small exact-gradient illustrations of four ways to optimize a probability vector (Section 3, Fig. 2)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class Mixture:
    def __init__(self, components, true_weights):
        self.f = np.asarray(components, float)
        self.m = np.asarray(true_weights) @ self.f

    def loss(self, pi):
        return -float(self.m @ np.log(pi @ self.f))

    def grad(self, pi):
        return -(self.f / (pi @ self.f)) @ self.m


class Categorical:
    """Supervised control: a categorical distribution fitted to fixed label frequencies q by cross-entropy."""
    def __init__(self, frequencies):
        self.q = np.asarray(frequencies, float)

    def loss(self, pi):
        return -float(self.q @ np.log(pi))

    def grad(self, pi):
        return -self.q / np.maximum(pi, 1e-300)


def project_simplex(v):
    """Euclidean projection onto the probability simplex (sort-based)."""
    s = np.sort(v)[::-1]
    css = np.cumsum(s)
    k = np.arange(1, len(v) + 1)
    rho = np.max(np.nonzero(s - css / k + 1.0 / k > 0)[0]) + 1
    return np.maximum(v - (css[rho - 1] - 1) / rho, 0.0)


RADIUS = 2.0


def to_pi(scheme, theta):
    if scheme == "sqrt":
        return theta ** 2 / np.sum(theta ** 2)
    if scheme == "softmax":
        e = np.exp(theta - theta.max())
        return e / e.sum()
    return theta


def from_pi(scheme, pi):
    if scheme == "sqrt":
        return RADIUS * np.sqrt(pi)
    if scheme == "softmax":
        return np.log(np.maximum(pi, 1e-300))
    return pi.copy()


def param_grad(scheme, theta, g):
    """Gradient of the loss with respect to the scheme's parameters, given g = d loss / d pi."""
    pi = to_pi(scheme, theta)
    if scheme == "sqrt":
        n2 = np.sum(theta ** 2)
        return 2 * (theta * g - (pi @ g) * theta) / n2
    if scheme == "softmax":
        return pi * (g - pi @ g)
    return g


def gd_step(scheme, theta, g, eta):
    if scheme == "eg":
        w = theta * np.exp(-eta * (g - g.min()))
        return w / w.sum()
    new = theta - eta * param_grad(scheme, theta, g)
    if scheme == "projected":
        return project_simplex(new)
    if scheme == "sqrt":
        return RADIUS * new / np.linalg.norm(new)
    return new


def run_gd(model, scheme, pi0, eta, steps, stop=None):
    theta = from_pi(scheme, np.asarray(pi0, float))
    path = [to_pi(scheme, theta)]
    for t in range(steps):
        theta = gd_step(scheme, theta, model.grad(path[-1]), eta)
        pi = to_pi(scheme, theta)
        if not np.all(np.isfinite(pi)):
            return path, None
        path.append(pi)
        if stop is not None and stop(pi):
            return path, t + 1
    return path, None


def run_adam(model, scheme, pi0, lr, steps, stop, b1=0.9, b2=0.999, eps=1e-8):
    theta = from_pi(scheme, np.asarray(pi0, float))
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    for t in range(1, steps + 1):
        g = param_grad(scheme, theta, model.grad(to_pi(scheme, theta)))
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        theta = theta - lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
        if scheme == "sqrt":
            theta = RADIUS * theta / np.linalg.norm(theta)
        if stop(to_pi(scheme, theta)):
            return t
    return None


ETAS = np.logspace(-3, 3, 61)


def best_eta(model, scheme, starts, target, tol, steps):
    """Constant step size minimizing the worst-case steps to reach |pi - target| < tol from every start."""
    best = (None, np.inf)
    for eta in ETAS:
        worst = 0
        for s in starts:
            _, n = run_gd(model, scheme, s, eta, steps, stop=lambda p: np.abs(p - target).max() < tol)
            if n is None:
                worst = np.inf
                break
            worst = max(worst, n)
        if worst < best[1]:
            best = (float(eta), worst)
    return best


SCHEMES = ["sqrt", "eg", "softmax", "projected"]


def trajectories():
    """Compare optimization trajectories on a three-component mixture from five initial conditions."""
    comps = [[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]]
    target = np.array([0.5, 0.3, 0.2])
    model = Mixture(comps, target)
    starts = [np.array(s) for s in ([0.96, 0.02, 0.02], [0.02, 0.96, 0.02], [0.02, 0.02, 0.96],
                                    [0.49, 0.49, 0.02], [0.02, 0.49, 0.49])]
    out = {"components": comps, "target": target.tolist(), "starts": [s.tolist() for s in starts], "schemes": {}}
    for scheme in SCHEMES:
        eta, worst = best_eta(model, scheme, starts, target, 1e-3, 20000)
        assert eta is not None, scheme
        steps = [run_gd(model, scheme, s, eta, 20000, stop=lambda p: np.abs(p - target).max() < 1e-3)[1]
                 for s in starts]
        paths = [run_gd(model, scheme, s, eta / 25, 50000, stop=lambda p: np.abs(p - target).max() < 1e-3)[0]
                 for s in starts]
        out["schemes"][scheme] = {"eta": eta, "worst_steps": worst, "steps": steps, "path_eta": eta / 25,
                                  "paths": [np.asarray(p)[::5].tolist() for p in paths]}
    return out


def revival():
    """Two components; a weight starting at eps must grow to 1/2."""
    model = Mixture([[0.8, 0.2], [0.2, 0.8]], [0.5, 0.5])
    target = np.array([0.5, 0.5])
    epsilons = [10.0 ** -k for k in range(1, 13)]
    starts = [np.array([1 - e, e]) for e in epsilons]
    out = {"epsilons": epsilons, "gd": {}, "adam": {}}
    for scheme in SCHEMES:
        eta, _ = best_eta(model, scheme, [np.array([0.9, 0.1]), np.array([0.1, 0.9])], target, 1e-3, 20000)
        steps = [run_gd(model, scheme, s, eta, 10 ** 6 if scheme == "softmax" else 10 ** 5,
                        stop=lambda p: p[1] > 0.25)[1] for s in starts]
        out["gd"][scheme] = {"eta": eta, "steps": steps}
    for scheme in ("sqrt", "softmax"):
        out["adam"][scheme] = {"lr": 0.01, "steps": [run_adam(model, scheme, s, 0.01, 10 ** 6, lambda p: p[1] > 0.25)
                                                      for s in starts]}
    supervised = Categorical(target)
    out["supervised"] = {}
    for scheme in SCHEMES:
        eta, _ = best_eta(supervised, scheme, [np.array([0.9, 0.1]), np.array([0.1, 0.9])], target, 1e-3, 20000)
        steps = [run_gd(supervised, scheme, s, eta, 10 ** 5, stop=lambda p: p[1] > 0.25)[1] for s in starts]
        out["supervised"][scheme] = {"eta": eta, "steps": steps}
    return out


def conditioning():
    """Optima with small entries (1 - 2d, d, d) for d from 0.1 to 0.001: steps from the uniform start until KL(pi* || pi) < 1e-6, with one constant step size per scheme for all d (rows of a transition matrix differ in sparsity but share a learning rate)."""
    comps = [[0.9, 0.05, 0.05], [0.05, 0.9, 0.05], [0.05, 0.05, 0.9]]
    deltas = [0.1, 0.03, 0.01, 0.003, 0.001]
    start = np.array([1 / 3, 1 / 3, 1 / 3])
    models = [(Mixture(comps, np.array([1 - 2 * d, d, d])), np.array([1 - 2 * d, d, d])) for d in deltas]
    out = {"components": comps, "deltas": deltas, "tolerance": "KL(pi* || pi) < 1e-6", "schemes": {}}
    for scheme in SCHEMES:
        best = (None, np.inf, None)
        for eta in ETAS:
            steps = []
            for model, target in models:
                _, n = run_gd(model, scheme, start, eta, 30000,
                              stop=lambda p, t=target: float(np.sum(t * np.log(t / np.maximum(p, 1e-300)))) < 1e-6)
                if n is None:
                    break
                steps.append(n)
            if len(steps) == len(models) and max(steps) < best[1]:
                best = (float(eta), max(steps), steps)
        out["schemes"][scheme] = {"eta": best[0], "steps": best[2]}
    return out


def main():
    result = {"trajectories": trajectories(), "revival": revival(),
              "conditioning": conditioning()}
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "data" / "simplex.json").write_text(json.dumps(result) + "\n")
    t = result["trajectories"]["schemes"]
    print({k: (v["eta"], v["worst_steps"]) for k, v in t.items()})
    for k, v in result["conditioning"]["schemes"].items():
        print("conditioning", k, v["eta"], v["steps"])
    r = result["revival"]
    for kind in ("gd", "adam", "supervised"):
        for k, v in r[kind].items():
            print(kind, k, v["steps"])


if __name__ == "__main__":
    main()
