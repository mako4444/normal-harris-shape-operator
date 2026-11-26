"""Figure of Experiment 1 (fig_e1_surfaces): prediction, measured aggregate and their ratio on the four surfaces.

    python -m figures.fig_e1_surfaces
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from figures.fig_overview import crop_box, render_heat, unit  # noqa: E402
from nhso.aggregate import aggregate, cap_constant, fibonacci_dirs  # noqa: E402
from nhso.surfaces import SURFACES, shape_quantities  # noqa: E402

NAMES = [("sphere", "Sphere"), ("ellipsoid", "Ellipsoid"), ("superquadric", "Superquadric"), ("torus", "Torus")]
VIEW = unit([0.45, -0.55, 0.70])


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/figures")
    ap.add_argument("--views", type=int, default=800)
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--cos_min", type=float, default=0.1)
    ap.add_argument("--ratio_range", type=float, default=0.1)
    ap.add_argument("--device", default="cuda:0")
    return ap.parse_args()


def main():
    args = parse_args()
    c = cap_constant(args.cos_min)
    jet, div = plt.get_cmap("jet"), plt.get_cmap("RdBu_r")
    cols = []
    for key, _ in NAMES:
        s = SURFACES[key]()
        q = shape_quantities(s.verts, s.grad, s.hess)
        pred = c * q["fro2"]
        rho = aggregate(s.verts, s.faces, q["normal"], fibonacci_dirs(args.views), image_size=args.res,
                        cos_min=args.cos_min, device=args.device)["rho"]
        lo, hi = np.percentile(pred, [1, 99])
        if hi - lo < 1e-6 * hi:                           # sphere: constant curvature
            lo, hi = pred.mean() * 0.9, pred.mean() * 1.1
        norm = lambda x: np.clip((x - lo) / (hi - lo), 0, 1)  # noqa: E731
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.clip((rho / pred - 1) / args.ratio_range * 0.5 + 0.5, 0, 1)
        flat = (q["fro2"] < np.quantile(q["fro2"], 0.1)) if np.ptp(q["fro2"]) > 1e-9 else np.zeros(len(pred), bool)
        ratio_rgb = div(ratio)
        ratio_rgb[flat] = (0.82, 0.82, 0.82, 1.0)
        cn = q["normal"][s.faces]
        fo = np.zeros(len(s.faces), bool)
        imgs = [render_heat(s.verts, s.faces, cn, fo, VIEW, cm[:, :3], res=700, dev=args.device)
                for cm in (jet(norm(pred)), jet(norm(rho)), ratio_rgb)]
        y0, y1, x0, x1 = crop_box((imgs[0] < 0.999).any(-1), 12)
        cols.append([im[y0:y1, x0:x1] for im in imgs])

    plt.rcParams.update({"font.size": 8})
    fig, axs = plt.subplots(3, 4, figsize=(7.0, 4.6), gridspec_kw=dict(wspace=0.02, hspace=0.04))
    rows = [r"predicted $0.685\,(\kappa_1^2+\kappa_2^2)$", r"measured $\rho_L$", r"ratio"]
    for j, col in enumerate(cols):
        for i in range(3):
            ax = axs[i, j]
            ax.imshow(col[i])
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if j == 0:
                ax.set_ylabel(rows[i], fontsize=8)
    fig.subplots_adjust(right=0.9)
    cax1 = fig.add_axes([0.915, 0.40, 0.012, 0.45])
    cb1 = fig.colorbar(matplotlib.cm.ScalarMappable(cmap=jet), cax=cax1, ticks=[0, 1])
    cb1.ax.set_yticklabels(["low", "high"])
    cax2 = fig.add_axes([0.915, 0.12, 0.012, 0.22])
    cb2 = fig.colorbar(matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(
        1 - args.ratio_range, 1 + args.ratio_range), cmap=div), cax=cax2,
        ticks=[1 - args.ratio_range, 1, 1 + args.ratio_range])
    cb2.ax.tick_params(labelsize=7)
    fig.canvas.draw()
    top = max(ax.get_position(original=False).y1 for ax in axs[0])
    for j, (_, title) in enumerate(NAMES):
        p = axs[0, j].get_position(original=False)
        fig.text(0.5 * (p.x0 + p.x1), top + 0.012, title, ha="center", va="bottom", fontsize=9)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_e1_surfaces.pdf", bbox_inches="tight")
    print("wrote", out / "fig_e1_surfaces.pdf")


if __name__ == "__main__":
    main()
