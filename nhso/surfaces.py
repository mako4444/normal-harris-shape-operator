"""Analytic test surfaces.

Each surface is the zero set of an implicit function f. Mesh vertices lie exactly on the
surface, and the normal and the shape operator at a vertex come from the analytic gradient
and Hessian of f: n = grad f / |grad f|, P = I - n n^T, S = P H P / |grad f|.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import numpy as np

__all__ = ["AnalyticSurface", "SURFACES", "shape_quantities", "icosphere"]


@dataclass
class AnalyticSurface:
    name: str
    verts: np.ndarray          # (V,3) float64, on the surface
    faces: np.ndarray          # (F,3) int64, counter-clockwise around the outward normal
    grad: Callable[[np.ndarray], np.ndarray]
    hess: Callable[[np.ndarray], np.ndarray]
    convex: bool


def shape_quantities(x: np.ndarray, grad, hess) -> Dict[str, np.ndarray]:
    """Per point: unit normal, shape operator S, ||dN||_F^2, Gaussian curvature K and k1 >= k2."""
    g = grad(x)
    gn = np.linalg.norm(g, axis=1)
    n = g / gn[:, None]
    P = np.eye(3)[None] - n[:, :, None] * n[:, None, :]
    S = P @ hess(x) @ P / gn[:, None, None]
    fro2 = np.einsum("nij,nij->n", S, S)
    tr = np.einsum("nii->n", S)
    K = 0.5 * (tr ** 2 - fro2)
    disc = np.sqrt(np.clip(tr ** 2 - 4.0 * K, 0.0, None))
    return {"normal": n, "S": S, "fro2": fro2, "K": K,
            "k1": 0.5 * (tr + disc), "k2": 0.5 * (tr - disc)}


def icosphere(subdiv: int) -> Tuple[np.ndarray, np.ndarray]:
    """Unit icosphere with outward faces."""
    t = (1.0 + 5 ** 0.5) / 2.0
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
         (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
         (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
         (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    verts = [np.array(p, float) / np.linalg.norm(p) for p in v]
    faces = f
    for _ in range(subdiv):
        cache: Dict[Tuple[int, int], int] = {}

        def mid(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = verts[a] + verts[b]
                verts.append(m / np.linalg.norm(m))
                cache[key] = len(verts) - 1
            return cache[key]

        new = []
        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new
    return np.asarray(verts), np.asarray(faces, dtype=np.int64)


def _sphere(r: float, subdiv: int) -> AnalyticSurface:
    v, f = icosphere(subdiv)
    return AnalyticSurface(
        "sphere", v * r, f,
        grad=lambda x: 2.0 * x,
        hess=lambda x: np.broadcast_to(2.0 * np.eye(3), (len(x), 3, 3)).copy(),
        convex=True)


def _ellipsoid(a: float, b: float, c: float, subdiv: int) -> AnalyticSurface:
    v, f = icosphere(subdiv)
    s = np.array([a, b, c])
    return AnalyticSurface(
        "ellipsoid", v * s, f,
        grad=lambda x: 2.0 * x / s ** 2,
        hess=lambda x: np.broadcast_to(np.diag(2.0 / s ** 2), (len(x), 3, 3)).copy(),
        convex=True)


def _superquadric(a: float, b: float, c: float, p: float, subdiv: int) -> AnalyticSurface:
    """f = sum |x_i / s_i|^p - 1; vertices are radial projections of an icosphere onto the surface."""
    v, f = icosphere(subdiv)
    s = np.array([a, b, c])
    lam = np.sum(np.abs(v / s) ** p, axis=1) ** (-1.0 / p)
    verts = v * lam[:, None]

    def grad(x):
        return p * np.sign(x) * np.abs(x) ** (p - 1) / s ** p

    def hess(x):
        d = p * (p - 1) * np.abs(x) ** (p - 2) / s ** p
        return np.einsum("ni,ij->nij", d, np.eye(3))

    return AnalyticSurface("superquadric", verts, f, grad, hess, convex=True)


def _torus(R: float, r: float, nu: int, nv: int) -> AnalyticSurface:
    u = np.linspace(0.0, 2.0 * np.pi, nu, endpoint=False)
    w = np.linspace(0.0, 2.0 * np.pi, nv, endpoint=False)
    U, W = np.meshgrid(u, w, indexing="ij")
    verts = np.stack([(R + r * np.cos(W)) * np.cos(U),
                      (R + r * np.cos(W)) * np.sin(U),
                      r * np.sin(W)], axis=-1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij")
    a = i * nv + j
    b = ((i + 1) % nu) * nv + j
    c = ((i + 1) % nu) * nv + (j + 1) % nv
    d = i * nv + (j + 1) % nv
    faces = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3),
                            np.stack([a, c, d], -1).reshape(-1, 3)]).astype(np.int64)

    def grad(x):
        rho = np.hypot(x[:, 0], x[:, 1])
        k = 2.0 * (rho - R) / rho
        return np.stack([k * x[:, 0], k * x[:, 1], 2.0 * x[:, 2]], axis=1)

    def hess(x):
        X, Y = x[:, 0], x[:, 1]
        rho = np.hypot(X, Y)
        q = (rho - R) / rho ** 3
        H = np.zeros((len(x), 3, 3))
        H[:, 0, 0] = 2.0 * (X ** 2 / rho ** 2 + q * Y ** 2)
        H[:, 1, 1] = 2.0 * (Y ** 2 / rho ** 2 + q * X ** 2)
        H[:, 0, 1] = H[:, 1, 0] = 2.0 * (X * Y / rho ** 2 - q * X * Y)
        H[:, 2, 2] = 2.0
        return H

    return AnalyticSurface("torus", verts, faces, grad, hess, convex=False)


def _orient_outward(s: AnalyticSurface) -> AnalyticSurface:
    """Make the winding of every face agree with the outward normal."""
    tri = s.verts[s.faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = np.einsum("ij,ij->i", fn, s.grad(tri.mean(1))) < 0
    s.faces[flip] = s.faces[flip][:, ::-1]
    return s


# All surfaces fit in [-0.5, 0.5]^3.
SURFACES: Dict[str, Callable[[], AnalyticSurface]] = {
    "sphere": lambda: _orient_outward(_sphere(0.4, 6)),
    "ellipsoid": lambda: _orient_outward(_ellipsoid(0.45, 0.30, 0.20, 6)),
    "superquadric": lambda: _orient_outward(_superquadric(0.40, 0.32, 0.25, 4.0, 6)),
    "torus": lambda: _orient_outward(_torus(0.32, 0.12, 480, 192)),
}
