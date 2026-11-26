"""Loading and preprocessing of ShapeNet meshes.

Preprocessing: merge coincident vertices, normalize the longest side to 0.9, repair the normals
(crease 30 degrees), split every edge longer than `hmax` (the geometry does not change), and
recompute the corner normals on the subdivided mesh.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch

__all__ = ["load_mesh", "split_long_edges", "prepare_mesh", "shapenet_path"]


def shapenet_path(root: str, synset: str, model_id: str) -> str:
    return f"{root}/{synset}/{model_id}/models/model_normalized.obj"


def load_mesh(path: str):
    import trimesh
    m = trimesh.load(path, force="mesh", process=False)
    m.merge_vertices()
    V = np.asarray(m.vertices, dtype=np.float64)
    F = np.asarray(m.faces, dtype=np.int64)
    V = V - 0.5 * (V.max(0) + V.min(0))
    V = V / (np.ptp(V, 0).max() / 0.9)
    return V, F


def _one_pass(V: np.ndarray, F: np.ndarray, hmax: float):
    e = np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1)          # edge k is opposite vertex (k+2)%3
    es = np.sort(e.reshape(-1, 2), 1)
    uniq, inv = np.unique(es, axis=0, return_inverse=True)
    inv = inv.reshape(-1, 3)
    L = np.linalg.norm(V[uniq[:, 0]] - V[uniq[:, 1]], axis=1)
    split = L > hmax
    if not split.any():
        return V, F, np.arange(len(F)), False
    mid_id = np.full(len(uniq), -1, dtype=np.int64)
    mid_id[split] = len(V) + np.arange(int(split.sum()))
    V = np.concatenate([V, 0.5 * (V[uniq[split, 0]] + V[uniq[split, 1]])])
    m = mid_id[inv]                                                     # midpoint of edge k, -1 if not split
    cut = m >= 0
    nc = cut.sum(1)
    out_f, out_p = [], []

    keep = nc == 0
    out_f.append(F[keep]); out_p.append(np.nonzero(keep)[0])

    for count in (1, 2):
        idx = np.nonzero(nc == count)[0]
        if len(idx) == 0:
            continue
        key = cut[idx] if count == 1 else ~cut[idx]
        r = np.argmax(key, 1)
        a = F[idx, r]; b = F[idx, (r + 1) % 3]; c = F[idx, (r + 2) % 3]
        mab = m[idx, r]; mbc = m[idx, (r + 1) % 3]; mca = m[idx, (r + 2) % 3]
        if count == 1:                                                  # ab split
            out_f += [np.stack([a, mab, c], 1), np.stack([mab, b, c], 1)]
            out_p += [idx, idx]
        else:                                                           # bc and ca split
            out_f += [np.stack([a, b, mbc], 1), np.stack([a, mbc, mca], 1), np.stack([mca, mbc, c], 1)]
            out_p += [idx, idx, idx]

    idx = np.nonzero(nc == 3)[0]
    if len(idx):
        a, b, c = F[idx, 0], F[idx, 1], F[idx, 2]
        mab, mbc, mca = m[idx, 0], m[idx, 1], m[idx, 2]
        out_f += [np.stack([a, mab, mca], 1), np.stack([b, mbc, mab], 1),
                  np.stack([c, mca, mbc], 1), np.stack([mab, mbc, mca], 1)]
        out_p += [idx] * 4
    return V, np.concatenate(out_f), np.concatenate(out_p), True


def split_long_edges(V: np.ndarray, F: np.ndarray, hmax: float, max_iter: int = 30
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bisect edges longer than hmax without T-junctions. Returns (V, F, parent face of each new face)."""
    V = V.astype(np.float64)
    F = F.astype(np.int64)
    parent = np.arange(len(F))
    for _ in range(max_iter):
        V, F, p, changed = _one_pass(V, F, hmax)
        parent = parent[p]
        if not changed:
            break
    return V, F, parent


def prepare_mesh(path: str, device, hmax: float = 0.012, max_faces: int | None = None):
    """Returns (V, F, corner normals (F,3,3), face_open (F,)) of a preprocessed ShapeNet mesh,
    or None when the subdivided mesh has more than `max_faces` faces."""
    from nhso.mesh_repair import face_corner_normals, repair_mesh_normals_full

    V0, F0 = load_mesh(path)
    Ft, _, fo = repair_mesh_normals_full(torch.as_tensor(V0, dtype=torch.float32, device=device),
                                         torch.as_tensor(F0, device=device), crease_deg=30.0)
    V, F, parent = split_long_edges(V0, Ft.cpu().numpy(), hmax)
    if max_faces is not None and len(F) > max_faces:
        return None
    cn = face_corner_normals(torch.as_tensor(V, dtype=torch.float32, device=device),
                             torch.as_tensor(F, device=device), crease_deg=30.0)
    return V, F, cn.cpu().numpy(), fo.cpu().numpy()[parent]
