"""Numerical check of Proposition 1(iii) (Appendix A): how far a square-root step and an exponentiated-gradient step land from the exact Fisher-Rao geodesic step in the natural-gradient direction, as the step size shrinks."""
from __future__ import annotations

import numpy as np


def fisher_rao(a, b):
    """Fisher-Rao distance between two distributions: twice the angle between their square-root vectors, computed as 4 arcsin(|sqrt(a) - sqrt(b)| / 2), which keeps its precision for nearby distributions (arccos does not)."""
    return 4 * np.arcsin(np.linalg.norm(np.sqrt(a) - np.sqrt(b)) / 2)


def main():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(6))
    g = rng.normal(size=6)
    gbar = p @ g
    u = 2 * np.sqrt(p)
    v = -(u / 2) * (g - gbar)
    assert abs(u @ v) < 1e-12
    speed = np.linalg.norm(v)
    print("eta       step      sqrt-geodesic  EG-geodesic")
    for eta in (1e-1, 3e-2, 1e-2, 3e-3):
        arc = eta * speed / 2
        geodesic = u * np.cos(arc) + 2 * (v / speed) * np.sin(arc)
        p_geodesic = geodesic ** 2 / 4
        w = u + eta * v
        p_sqrt = (2 * w / np.linalg.norm(w)) ** 2 / 4
        e = p * np.exp(-eta * (g - gbar))
        p_eg = e / e.sum()
        print(f"{eta:<8.0e}  {fisher_rao(p, p_geodesic):.2e}  {fisher_rao(p_sqrt, p_geodesic):.2e}       "
              f"{fisher_rao(p_eg, p_geodesic):.2e}")


if __name__ == "__main__":
    main()
