"""Experiment 3, view budget on the analytic surfaces.

The single-view trace response of a vertex is H_d = tr W - d^T W d. For each vertex, the measured
variance of its single-view responses is compared with the variance of H_d over the views in
which the vertex is visible. For each budget L, L visible views are drawn 50 times, and the
root-mean-square relative error of their average with respect to the average over all visible
views is recorded.

    python -m experiments.e3_budget_analytic
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from nhso.aggregate import aggregate, random_dirs
from nhso.io import out_dir, write_csv
from nhso.surfaces import SURFACES, shape_quantities


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/e3_budget_analytic")
    ap.add_argument("--surfaces", default="ellipsoid,superquadric,torus")
    ap.add_argument("--views", type=int, default=400)
    ap.add_argument("--budgets", default="5,10,17,35,70", help="numbers of visible views")
    ap.add_argument("--n_eval", type=int, default=3000)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--n_boot", type=int, default=50)
    ap.add_argument("--device", default="cuda:0")
    return ap.parse_args()


def budget_errors(pv: np.ndarray, budgets, n_boot: int, rng) -> dict:
    """pv: (L,P) single-view responses, NaN where not visible."""
    full = np.nanmean(pv, 0)
    out = {}
    for b in budgets:
        errs = []
        for p in range(pv.shape[1]):
            v = pv[:, p]
            v = v[np.isfinite(v)]
            if len(v) < 2 * b or not np.isfinite(full[p]) or full[p] <= 0:
                continue
            m = np.array([rng.choice(v, b, replace=False).mean() for _ in range(n_boot)])
            errs.append(np.sqrt(np.mean((m / full[p] - 1.0) ** 2)))
        errs = np.asarray(errs)
        out[b] = {"frac_gt10": float((errs > 0.10).mean()) if len(errs) else float("nan"),
                  "med_err": float(np.median(errs)) if len(errs) else float("nan")}
    return out


def main():
    args = parse_args()
    out = out_dir(args.out, args)
    budgets = [int(b) for b in args.budgets.split(",")]
    rng = np.random.default_rng(0)
    dirs = random_dirs(args.views, seed=1)
    rows = []
    for name in args.surfaces.split(","):
        s = SURFACES[name]()
        q = shape_quantities(s.verts, s.grad, s.hess)
        W = q["S"] @ q["S"]
        idx = rng.choice(len(s.verts), min(args.n_eval, len(s.verts)), replace=False)
        o = aggregate(s.verts, s.faces, q["normal"], dirs, image_size=args.res, per_view_idx=idx, device=args.device)
        pv = o["per_view"][0]                                   # (L,P)
        ratios = []
        for p, v in enumerate(idx):
            seen = np.isfinite(pv[:, p])
            if seen.sum() < 20:
                continue
            h = np.trace(W[v]) - np.einsum("li,ij,lj->l", dirs[seen], W[v], dirs[seen])
            ratios.append(np.var(pv[seen, p]) / np.var(h))
        row = {"surface": name, "var_ratio_med": float(np.median(ratios)),
               "var_ratio_p05": float(np.quantile(ratios, 0.05)), "var_ratio_p95": float(np.quantile(ratios, 0.95))}
        for b, e in budget_errors(pv, budgets, args.n_boot, rng).items():
            row[f"L{b}_frac_gt10"] = e["frac_gt10"]
            row[f"L{b}_med_err"] = e["med_err"]
        rows.append(row)
        print(json.dumps(row), flush=True)
    write_csv(out / "e3_budget_analytic.csv", rows)
    print("wrote", out / "e3_budget_analytic.csv")


if __name__ == "__main__":
    main()
