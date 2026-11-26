"""Closed-form quantities quoted in Chapter 5.

    python -m experiments.closed_form_checks
"""

from __future__ import annotations

import numpy as np

from nhso.aggregate import cap_constant
from nhso.surfaces import SURFACES, shape_quantities

MU0 = 0.1
ALPHA_H = 0.04


def cap_relvar(mu0: float, k1k2_over_F_sq: float) -> float:
    """Relative variance of a single view for directions uniform on the cap mu >= mu0 (Appendix B.3)."""
    e2 = (1 + mu0 + mu0 ** 2) / 3
    e4 = (1 + mu0 + mu0 ** 2 + mu0 ** 3 + mu0 ** 4) / 5
    m = 1 - 2 * e2 + e4
    gamma = 0.5 * (1 + e2)
    return (e2 + 3 * m / 8 - m / 2 * k1k2_over_F_sq) / gamma ** 2 - 1


def main():
    c = cap_constant(MU0)
    print(f"constant on the cap mu >= {MU0}: {c:.4f}")
    print(f"three channels, predicted ratio 1/c: {1 / c:.3f}")

    hi, lo = cap_relvar(MU0, 0.0), cap_relvar(MU0, 0.25)
    print(f"relative variance of a single view: [{lo:.4f}, {hi:.4f}]")
    for L in (17, 18):
        print(f"  relative error bound with L = {L}: {np.sqrt(hi / L):.4f}")

    thr = 8 * ALPHA_H / (5 + 4 * ALPHA_H)
    print(f"Harris (alpha_H = {ALPHA_H}) expected negative where (k1 k2)^2 < {thr:.4f} ||dN||^4")
    for name in ("ellipsoid", "superquadric", "torus"):
        s = SURFACES[name]()
        q = shape_quantities(s.verts, s.grad, s.hess)
        frac = float(np.mean(q["K"] ** 2 < thr * q["fro2"] ** 2))
        r = float(np.linalg.norm(s.verts, axis=1).max())
        print(f"  {name:12s} fraction of vertices: {frac:.3f}   largest distance from the center: {r:.3f}")
        if name == "torus":
            print(f"  torus: max / min of k1^2 + k2^2 = {q['fro2'].max() / q['fro2'].min():.3f}")


if __name__ == "__main__":
    main()
