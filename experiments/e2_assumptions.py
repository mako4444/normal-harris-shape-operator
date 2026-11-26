"""Experiment 2: relaxing the assumptions one at a time.

For each setting, the aggregate is compared with the prediction tr W - tr(Sigma_x W), where
Sigma_x is the second moment of the views in which vertex x is visible. For the determinant,
the prediction is (k1 k2)^2 N^T Sigma_x N.

    python -m experiments.e2_assumptions
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from scipy.stats import spearmanr

from nhso.aggregate import aggregate, cap_constant, fibonacci_dirs
from nhso.io import out_dir, write_csv
from nhso.surfaces import SURFACES, shape_quantities


def ring_dirs(elev_deg, n_per_ring: int) -> np.ndarray:
    out = []
    for e in elev_deg:
        el = np.deg2rad(e)
        az = np.linspace(0, 2 * np.pi, n_per_ring, endpoint=False)
        out.append(np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.full_like(az, np.sin(el))], 1))
    return np.concatenate(out)


def camera_layouts(L: int):
    return {"uniform": fibonacci_dirs(L),
            "upper hemisphere": fibonacci_dirs(2 * L)[:L],
            "three rings": ring_dirs([-30, 0, 30], L // 3),
            "one ring at 30 deg": ring_dirs([30], L)}


def settings(L: int):
    lay = camera_layouts(L)
    fib = lay["uniform"]
    return [
        ("ideal", "trace", dict(dirs=fib)),
        ("perspective d=1.5", "trace", dict(dirs=fib, projection="persp", cam_dist=1.5)),
        ("perspective d=3", "trace", dict(dirs=fib, projection="persp", cam_dist=3.0)),
        ("upper hemisphere", "trace", dict(dirs=lay["upper hemisphere"])),
        ("three rings", "trace", dict(dirs=lay["three rings"])),
        ("one ring at 30 deg", "trace", dict(dirs=lay["one ring at 30 deg"])),
        ("pixel-length gradients", "trace", dict(dirs=fib, metric="image")),
        ("area-weighted views", "trace", dict(dirs=fib, view_weight="area")),
        ("three channels", "trace", dict(dirs=fib, channels="full3")),
        ("determinant", "det", dict(dirs=fib)),
        ("harris k=0.04", "harris", dict(dirs=fib)),
    ]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/e2")
    ap.add_argument("--surfaces", default="ellipsoid,superquadric,torus")
    ap.add_argument("--views", type=int, default=198)
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--cos_min", type=float, default=0.1)
    ap.add_argument("--sigma_px", type=float, default=1.0)
    ap.add_argument("--flat_quantile", type=float, default=0.1)
    ap.add_argument("--device", default="cuda:0")
    return ap.parse_args()


def main():
    args = parse_args()
    out = out_dir(args.out, args)
    c0 = cap_constant(args.cos_min)
    rows = []
    for name in args.surfaces.split(","):
        s = SURFACES[name]()
        q = shape_quantities(s.verts, s.grad, s.hess)
        F, K, n = q["fro2"], q["K"], q["normal"]
        W = q["S"] @ q["S"]
        keep_F = F >= np.quantile(F, args.flat_quantile)
        cache = {}
        for label, resp, kw in settings(args.views):
            key = tuple(sorted((k, v if not isinstance(v, np.ndarray) else v.tobytes()) for k, v in kw.items()))
            t = time.time()
            if key not in cache:
                cache[key] = aggregate(s.verts, s.faces, n, image_size=args.res, sigma_px=args.sigma_px,
                                       cos_min=args.cos_min, device=args.device, **kw)
            o = cache[key]
            Sg = o["sigma2"]
            ok = np.isfinite(o["rho"]) & (o["n_views"] >= 3)
            row = {"surface": name, "setting": label, "response": resp, "coverage": float(ok.mean())}
            if resp == "trace":
                x = o["rho"]
                pred = np.einsum("vii->v", W) - np.einsum("vij,vji->v", Sg, W)
                m = ok & keep_F
                row.update(ratio_const=float(np.median(x[m] / (c0 * F[m]))),
                           ratio_pred=float(np.median(x[m] / pred[m])),
                           pred_p05=float(np.quantile(x[m] / pred[m], 0.05)),
                           pred_p95=float(np.quantile(x[m] / pred[m], 0.95)),
                           spearman=float(spearmanr(x[ok], F[ok])[0]))
            elif resp == "det":
                x = o["rho_det"]
                pred = K ** 2 * np.einsum("vi,vij,vj->v", n, Sg, n)
                m = ok & (K ** 2 >= np.quantile(K ** 2, args.flat_quantile))
                row.update(ratio_pred=float(np.median(x[m] / pred[m])),
                           pred_p05=float(np.quantile(x[m] / pred[m], 0.05)),
                           pred_p95=float(np.quantile(x[m] / pred[m], 0.95)),
                           spearman=float(spearmanr(x[ok], F[ok])[0]),
                           spearman_K2=float(spearmanr(x[ok], K[ok] ** 2)[0]))
            else:
                x = o["rho_harris"]
                row.update(spearman=float(spearmanr(x[ok], F[ok])[0]),
                           spearman_K2=float(spearmanr(x[ok], K[ok] ** 2)[0]),
                           frac_negative=float((x[ok] < 0).mean()))
            row["sec"] = time.time() - t
            rows.append(row)
            print(row, flush=True)
    write_csv(out / "e2_results.csv", rows, ["surface", "setting", "response", "ratio_const", "ratio_pred",
                                              "pred_p05", "pred_p95", "spearman", "spearman_K2",
                                              "frac_negative", "coverage", "sec"])
    print("wrote", out / "e2_results.csv")


if __name__ == "__main__":
    main()
