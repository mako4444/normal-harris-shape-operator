"""Experiment 1: the constant on analytic surfaces.

Median ratio between the aggregate trace response and kappa_1^2 + kappa_2^2, and its rank
correlation, over the number of views L and the image resolution. One extra row per surface
uses the flat-normal renderer.

    python -m experiments.e1_constant
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from scipy.stats import spearmanr

from nhso.aggregate import aggregate, cap_constant, fibonacci_dirs
from nhso.flat_renderer import flat_normal_aggregate
from nhso.io import out_dir, write_csv
from nhso.surfaces import SURFACES, shape_quantities


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/e1")
    ap.add_argument("--surfaces", default="sphere,ellipsoid,superquadric,torus")
    ap.add_argument("--views", default="25,50,100,200,400")
    ap.add_argument("--resolutions", default="128,256,512,1024")
    ap.add_argument("--fixed_views", type=int, default=200, help="L of the resolution sweep")
    ap.add_argument("--fixed_res", type=int, default=512, help="resolution of the view sweep")
    ap.add_argument("--cos_min", type=float, default=0.1)
    ap.add_argument("--sigma_px", type=float, default=1.0)
    ap.add_argument("--flat_quantile", type=float, default=0.1,
                    help="the ratio leaves out this fraction of the flattest vertices")
    ap.add_argument("--device", default="cuda:0")
    return ap.parse_args()


def stats(rho: np.ndarray, F: np.ndarray, flat_q: float) -> dict:
    ok = np.isfinite(rho)
    keep = ok & (F >= np.quantile(F, flat_q))
    r = rho[keep] / F[keep]
    sp = spearmanr(rho[ok], F[ok])[0] if np.ptp(F) > 1e-9 else float("nan")
    return {"ratio_med": float(np.median(r)), "ratio_p05": float(np.quantile(r, 0.05)),
            "ratio_p95": float(np.quantile(r, 0.95)), "spearman": float(sp), "coverage": float(ok.mean())}


def main():
    args = parse_args()
    out = out_dir(args.out, args)
    const = cap_constant(args.cos_min)
    views = [int(x) for x in args.views.split(",")]
    resos = [int(x) for x in args.resolutions.split(",")]
    rows = []
    for name in args.surfaces.split(","):
        s = SURFACES[name]()
        q = shape_quantities(s.verts, s.grad, s.hess)
        F = q["fro2"]
        grid = [(L, args.fixed_res) for L in views] + [(args.fixed_views, R) for R in resos if R != args.fixed_res]
        for L, R in grid:
            t = time.time()
            o = aggregate(s.verts, s.faces, q["normal"], fibonacci_dirs(L), image_size=R,
                          sigma_px=args.sigma_px, cos_min=args.cos_min, device=args.device)
            rows.append({"surface": name, "renderer": "smooth", "L": L, "res": R, "const": const,
                         **stats(o["rho"], F, args.flat_quantile), "sec": time.time() - t})
            print(rows[-1], flush=True)
        t = time.time()
        flat = flat_normal_aggregate(s.verts.astype(np.float32), s.faces, args.fixed_views, args.fixed_res,
                                     sigma=args.sigma_px, device=args.device)
        rows.append({"surface": name, "renderer": "flat", "L": args.fixed_views, "res": args.fixed_res,
                     "spearman": float(spearmanr(flat, F)[0]) if np.ptp(F) > 1e-9 else float("nan"),
                     "sec": time.time() - t})
        print(rows[-1], flush=True)
    write_csv(out / "e1_results.csv", rows, ["surface", "renderer", "L", "res", "const", "ratio_med", "ratio_p05",
                                              "ratio_p95", "spearman", "coverage", "sec"])
    print("wrote", out / "e1_results.csv")


if __name__ == "__main__":
    main()
