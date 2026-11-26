"""Experiment 3, view budget on ShapeNet.

Uses the single-view responses stored by e3_build_targets.py (256 random views, 2048 points per
model). Points with at least 20 visible views and a positive mean enter; of these, the half with
the larger mean response is kept. Per category the script reports the median relative variance of
a single view, the number of visible views that gives a relative error of 10% (relative variance
/ 0.01), and the fraction of points whose relative error exceeds 10% with L visible views
(L views drawn without replacement 50 times; only points with at least 2L visible views).

    python -m experiments.e3_budget_shapenet --data data/e3_targets
"""

from __future__ import annotations

import argparse
import collections
import csv
from pathlib import Path

import numpy as np

from nhso.io import out_dir, write_csv

CATS = ["airplane", "car", "lamp", "chair", "table"]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/e3_targets")
    ap.add_argument("--out", default="outputs/e3_budget_shapenet")
    ap.add_argument("--budgets", default="17,35")
    ap.add_argument("--n_boot", type=int, default=50)
    ap.add_argument("--min_vis", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def model_errors(pv: np.ndarray, budgets, n_boot: int, min_vis: int, rng):
    vis = np.isfinite(pv)
    n = vis.sum(0)
    with np.errstate(all="ignore"):
        mu, var = np.nanmean(pv, 0), np.nanvar(pv, 0)
    ok = (n >= min_vis) & (mu > 0)
    top = ok & (mu >= np.quantile(mu[ok], 0.5))
    rv = var / mu ** 2
    x0 = np.where(vis, pv, 0.0)
    out = {"rv_top": float(np.median(rv[top])), "n_top": int(top.sum())}
    for L in budgets:
        P = np.flatnonzero(top & (n >= 2 * L))
        x, vv = x0[:, P], vis[:, P]
        sq = np.zeros(len(P))
        for _ in range(n_boot):
            key = rng.random(x.shape)
            key[~vv] = np.inf                                   # draw among the visible views only
            idx = np.argpartition(key, L, axis=0)[:L]
            sq += (np.take_along_axis(x, idx, 0).mean(0) / mu[P] - 1.0) ** 2
        out[L] = (np.sqrt(sq / n_boot), len(P))
    return out


def main():
    args = parse_args()
    out = out_dir(args.out, args)
    budgets = [int(b) for b in args.budgets.split(",")]
    rng = np.random.default_rng(args.seed)
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    data = Path(args.data)
    files = sorted(data / r["file"] for r in csv.DictReader(open(data / "index.csv")))
    for i, f in enumerate(files):
        cat = f.name.split("_")[0]
        r = model_errors(np.load(f)["per_view"].astype(np.float32), budgets, args.n_boot, args.min_vis, rng)
        acc[cat]["rv_top"].append(r["rv_top"])
        acc[cat]["n_top"].append(r["n_top"])
        for L in budgets:
            e, k = r[L]
            acc[cat][f"err{L}"].append(e)
            acc[cat][f"elig{L}"].append(k)
        if i % 50 == 0:
            print(f"{i}/{len(files)}", flush=True)

    rows = []
    for cat in CATS:
        a = acc[cat]
        row = {"category": cat, "models": len(a["rv_top"]), "relvar_top50": float(np.median(a["rv_top"])),
               "views_rule": float(np.median(a["rv_top"]) / 0.01)}
        for L in budgets:
            e = np.concatenate(a[f"err{L}"])
            row[f"L{L}_frac_gt10"] = float((e > 0.10).mean())
            row[f"L{L}_med_err"] = float(np.median(e))
            row[f"L{L}_eligible_share"] = float(np.sum(a[f"elig{L}"]) / np.sum(a["n_top"]))
        rows.append(row)
        print(row, flush=True)
    write_csv(out / "e3_budget_shapenet.csv", rows)
    print("wrote", out / "e3_budget_shapenet.csv")


if __name__ == "__main__":
    main()
