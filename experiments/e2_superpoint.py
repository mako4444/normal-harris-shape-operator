"""Experiment 2, learned detector: SuperPoint scores on normal maps, aggregated with the same
views and visibility masks as the trace response.

Two encodings of the normal map are fed to SuperPoint:
    gray  sqrt(1 - n_x^2 - n_y^2), invariant to a rotation about the optical axis
    rgb   (n + 1) / 2 in the camera axes of PyTorch3D, converted to gray by SuperPoint

    python -m experiments.e2_superpoint --weights data/superpoint_v1.pth
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
from scipy.stats import spearmanr

from nhso.aggregate import aggregate, fibonacci_dirs
from nhso.io import out_dir, write_csv
from nhso.superpoint import detect_dense, load_superpoint
from nhso.surfaces import SURFACES, shape_quantities


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/e2_superpoint")
    ap.add_argument("--surfaces", default="ellipsoid,superquadric,torus")
    ap.add_argument("--views", type=int, default=100)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--weights", default="data/superpoint_v1.pth")
    ap.add_argument("--device", default="cuda:0")
    return ap.parse_args()


def make_scorer(sp):
    def f(nmap, valid, _z):
        n = torch.stack([nmap[..., 0], nmap[..., 1], -nmap[..., 2]], -1)   # z towards the camera
        v = valid[..., None].float()
        gray = (1.0 - n[..., 0] ** 2 - n[..., 1] ** 2).clamp_min(0).sqrt()[..., None].expand(-1, -1, -1, 3) * v
        rgb = 0.5 * (n + 1.0) * v
        outs = []
        for img in (gray, rgb):
            det = detect_dense(sp, img.contiguous(), chunk=4)
            H, W = det.shape[1:]
            full = torch.zeros(valid.shape, device=valid.device, dtype=det.dtype)
            full[:, :H, :W] = det
            outs.append(full)
        return torch.stack(outs, 0)
    return f


def main():
    args = parse_args()
    out = out_dir(args.out, args)
    scorer = make_scorer(load_superpoint(args.weights, args.device))
    rows = []
    for name in args.surfaces.split(","):
        s = SURFACES[name]()
        q = shape_quantities(s.verts, s.grad, s.hess)
        F = q["fro2"]
        o = aggregate(s.verts, s.faces, q["normal"], fibonacci_dirs(args.views), image_size=args.res,
                      device=args.device, extra_scores=scorer)
        ok = np.isfinite(o["rho"])
        for lab, x in (("trace", o["rho"]), ("superpoint_gray", o["rho_extra"][0]),
                       ("superpoint_rgb", o["rho_extra"][1])):
            rows.append({"surface": name, "response": lab, "spearman": float(spearmanr(x[ok], F[ok])[0])})
            print(rows[-1], flush=True)
    write_csv(out / "e2_superpoint_results.csv", rows)
    print("wrote", out / "e2_superpoint_results.csv")


if __name__ == "__main__":
    main()
