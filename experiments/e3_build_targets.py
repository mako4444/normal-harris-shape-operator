"""Experiment 3, data: single-view trace responses of 2048 points per ShapeNet model in 256 random views.

A target for any number of views L is the average over the visible views in a subset of L of the
256 columns; the reference target averages all of them. Models are read from splits/e3_models.csv;
models with more than 1.5M faces after subdivision are skipped.

Points: subdivided vertices that are visible in at least `min_visible` views (counted in a quick
pass with a quarter of the views at 256 px), reduced to 2048 by farthest-point sampling.

Output: <out>/<split>/<category>_<model_id>.npz with xyz (P,3), normal (P,3), per_view (V,P) float16
and dirs (V,3), plus <out>/index.csv.

    python -m experiments.e3_build_targets --shapenet_root /path/to/ShapeNetCore.v2
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from nhso.aggregate import aggregate, random_dirs
from nhso.mesh_ops import prepare_mesh, shapenet_path


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapenet_root", required=True)
    ap.add_argument("--models", default="splits/e3_models.csv")
    ap.add_argument("--out", default="data/e3_targets")
    ap.add_argument("--views", type=int, default=256)
    ap.add_argument("--points", type=int, default=2048)
    ap.add_argument("--min_visible", type=int, default=8)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--scale", type=float, default=0.02, help="smoothing of the normal map before differentiation")
    ap.add_argument("--hmax", type=float, default=0.012)
    ap.add_argument("--max_faces", type=int, default=1_500_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    return ap.parse_args()


def fps(x: torch.Tensor, n: int) -> torch.Tensor:
    from pytorch3d.ops import sample_farthest_points
    _, idx = sample_farthest_points(x[None], K=n, random_start_point=False)
    return idx[0]


def main():
    args = parse_args()
    out = Path(args.out)
    dev = torch.device(args.device)
    dirs = random_dirs(args.views, seed=args.seed + 1)
    index = []
    for r in csv.DictReader(open(args.models)):
        split, cat, mid = r["split"], r["category"], r["model_id"]
        f = out / split / f"{cat}_{mid}.npz"
        rel = f"{split}/{cat}_{mid}.npz"
        if f.exists():
            index.append((split, cat, mid, rel))
            continue
        t0 = time.time()
        mesh = prepare_mesh(shapenet_path(args.shapenet_root, r["synset"], mid), dev, args.hmax, args.max_faces)
        if mesh is None:
            print(f"skip {cat}/{mid}: more than {args.max_faces} faces", flush=True)
            continue
        V, F, cn, fopen = mesh
        Vt = torch.as_tensor(V, dtype=torch.float32, device=dev)
        o = aggregate(V, F, cn, dirs[: args.views // 4], image_size=256, face_open=fopen, device=args.device)
        cand = np.nonzero(o["n_views"] >= max(1, args.min_visible // 4))[0]
        if len(cand) < args.points:
            print(f"skip {cat}/{mid}: {len(cand)} visible vertices", flush=True)
            continue
        sel = cand[fps(Vt[torch.as_tensor(cand, device=dev)], args.points).cpu().numpy()]
        o2 = aggregate(V, F, cn, dirs, image_size=args.res, pre_sigma_world=args.scale,
                       face_open=fopen, device=args.device, per_view_idx=sel)
        vn = np.zeros((len(V), 3))
        np.add.at(vn, F.reshape(-1), cn.reshape(-1, 3))
        vn = vn[sel] / np.maximum(np.linalg.norm(vn[sel], axis=1, keepdims=True), 1e-12)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, xyz=V[sel].astype(np.float32), normal=vn.astype(np.float32),
                            per_view=o2["per_view"][0].astype(np.float16), dirs=dirs.astype(np.float32))
        index.append((split, cat, mid, rel))
        print(json.dumps({"split": split, "cat": cat, "id": mid, "F": len(F), "sec": round(time.time() - t0, 1)}),
              flush=True)
        torch.cuda.empty_cache()
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "index.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "cat", "model_id", "file"])
        w.writerows(index)
    print("done", len(index), flush=True)


if __name__ == "__main__":
    main()
