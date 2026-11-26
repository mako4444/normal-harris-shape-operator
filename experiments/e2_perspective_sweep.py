"""Experiment 2, perspective projection: median ratio to the prediction over the camera distance d.

    python -m experiments.e2_perspective_sweep
"""

from __future__ import annotations

import argparse

import numpy as np

from nhso.aggregate import aggregate, fibonacci_dirs
from nhso.io import out_dir, write_csv
from nhso.surfaces import SURFACES, shape_quantities


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/e2_perspective")
    ap.add_argument("--surfaces", default="ellipsoid,superquadric")
    ap.add_argument("--dists", default="1.5,3,6,12,24")
    ap.add_argument("--views", type=int, default=198)
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    out = out_dir(args.out, args)
    rows = []
    for name in args.surfaces.split(","):
        s = SURFACES[name]()
        q = shape_quantities(s.verts, s.grad, s.hess)
        W = q["S"] @ q["S"]
        for d in [float(x) for x in args.dists.split(",")]:
            o = aggregate(s.verts, s.faces, q["normal"], fibonacci_dirs(args.views), image_size=args.res,
                          projection="persp", cam_dist=d, device=args.device)
            pred = np.einsum("vii->v", W) - np.einsum("vij,vji->v", o["sigma2"], W)
            ok = np.isfinite(o["rho"]) & (q["fro2"] >= np.quantile(q["fro2"], 0.1))
            r = float(np.median(o["rho"][ok] / pred[ok]))
            rows.append({"surface": name, "dist": d, "ratio_pred": r, "excess_times_d": (r - 1) * d})
            print(rows[-1], flush=True)
    write_csv(out / "perspective_results.csv", rows)
    print("wrote", out / "perspective_results.csv")


if __name__ == "__main__":
    main()
