"""Figure of Experiment 2 (fig_e2_layouts): the camera layouts, L = 198 directions each.

    python -m figures.fig_e2_layouts
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LightSource, LinearSegmentedColormap  # noqa: E402

from experiments.e2_assumptions import camera_layouts  # noqa: E402

ELEV, AZIM = 18, -55
TITLES = {"uniform": "Uniform", "upper hemisphere": "Upper hemisphere", "three rings": "Three rings",
          "one ring at 30 deg": "One ring at 30°"}


def draw(ax, dirs):
    u, v = np.mgrid[0:2 * np.pi:80j, 0:np.pi:40j]
    X, Y, Z = np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)
    rgb = LightSource(azdeg=315, altdeg=40).shade(
        Z, cmap=LinearSegmentedColormap.from_list("s", ["#cdd8e8", "#f5f8fc"]), blend_mode="soft")
    ax.computed_zorder = False
    e, a = np.radians(ELEV), np.radians(AZIM)
    view = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    back = dirs @ view <= 0
    ax.scatter(*(1.01 * dirs[back]).T, s=1.6, c="#7f8aa0", depthshade=False, linewidths=0, zorder=0)
    ax.plot_surface(X, Y, Z, facecolors=rgb, linewidth=0, shade=False, zorder=1, alpha=0.72)
    t = np.linspace(0, 2 * np.pi, 160)
    curves = [np.stack([np.cos(np.radians(la)) * np.cos(t), np.cos(np.radians(la)) * np.sin(t),
                        np.full_like(t, np.sin(np.radians(la)))], 1) for la in np.linspace(-60, 60, 5)]
    curves += [np.stack([np.cos(t) * np.cos(lo), np.cos(t) * np.sin(lo), np.sin(t)], 1)
               for lo in np.linspace(0, np.pi, 7)[:-1]]
    for p in curves:
        p = p.copy()
        p[p @ view < 0] = np.nan
        ax.plot(*p.T, color="#b7c4d6", lw=0.3, zorder=2)
    ax.scatter(*(1.01 * dirs[~back]).T, s=2.2, c="#1f2d4d", depthshade=False, linewidths=0, zorder=3)
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)
    ax.set_axis_off()
    ax.set_box_aspect((1, 1, 1), zoom=1.3)
    ax.view_init(elev=ELEV, azim=AZIM)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/figures")
    ap.add_argument("--views", type=int, default=198)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(3.45, 1.08))
    for k, (key, dirs) in enumerate(camera_layouts(args.views).items()):
        ax = fig.add_axes([k * 0.25, 0.13, 0.25, 0.87], projection="3d")
        draw(ax, dirs)
        fig.text(k * 0.25 + 0.125, 0.0, TITLES[key], ha="center", va="bottom", fontsize=6.5)
    fig.savefig(out / "fig_e2_layouts.pdf", bbox_inches="tight", pad_inches=0.01)
    print("wrote", out / "fig_e2_layouts.pdf")


if __name__ == "__main__":
    main()
