"""Figures of Chapter 5: the overview (fig_overview) and the views with a single-view response (fig_views_response).

    python -m figures.fig_overview --shapenet_root /path/to/ShapeNetCore.v2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LightSource, LinearSegmentedColormap  # noqa: E402

from nhso.aggregate import aggregate, fibonacci_dirs  # noqa: E402
from nhso.mesh_ops import prepare_mesh, shapenet_path  # noqa: E402

MODEL = ("02691156", "f59a2be8fd084418bbf3143b1cb6076a")
NM_BG = np.array([128, 128, 255]) / 255.0          # background of a tangent-space normal map
GRID_BLUE = "#9aabc4"
RED, BLUE = "#d0312d", "#2b6cc4"


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


SHOW_DIRS = np.stack([unit([0.35, 0.75, 0.55]), unit([-0.8, 0.35, 0.45]), unit([0.2, 0.3, -0.93])])
HERO_DIR = unit([0.55, 0.6, 0.58])
FRONT_DIR = unit([0.15, 0.2, -1.0])                  # ShapeNet airplanes face -z


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapenet_root", required=True)
    ap.add_argument("--out", default="outputs/figures")
    ap.add_argument("--views", type=int, default=200)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--scale", type=float, default=0.02)
    ap.add_argument("--cam_views", type=int, default=32)
    ap.add_argument("--cam_radius", type=float, default=0.55)
    ap.add_argument("--cam_icon", type=float, default=0.07)
    ap.add_argument("--device", default="cuda:0")
    return ap.parse_args()


# ---------------------------------------------------------------- rendering
def _raster(V, F, d, dev, res):
    from pytorch3d.renderer import FoVOrthographicCameras, look_at_view_transform
    from pytorch3d.structures import Meshes

    from nhso.raster import raster_settings, rasterize

    Vt = torch.as_tensor(V, dtype=torch.float32, device=dev)
    Ft = torch.as_tensor(F, device=dev)
    up = (0.0, 0.0, 1.0) if abs(d[1]) > 0.95 else (0.0, 1.0, 0.0)
    R, T = look_at_view_transform(eye=torch.as_tensor(2.0 * d[None], dtype=torch.float32), at=((0, 0, 0),),
                                  up=(up,), device=dev)
    cam = FoVOrthographicCameras(R=R, T=T, min_x=-0.55, max_x=0.55, min_y=-0.55, max_y=0.55,
                                 znear=0.05, zfar=4.0, device=dev)
    return rasterize(Meshes(verts=[Vt], faces=[Ft]), cam, raster_settings((res, res), len(F))), R, Ft


def _pixel_normals(frag, R, cn, fopen, dev):
    from pytorch3d.renderer.mesh.utils import interpolate_face_attributes
    n = torch.as_tensor(cn, dtype=torch.float32, device=dev)
    back = (n.mean(1) @ R[0])[:, 2] > 0
    n = torch.where((back & torch.as_tensor(fopen, device=dev))[:, None, None], -n, n)
    nw = interpolate_face_attributes(frag.pix_to_face, frag.bary_coords, n)[0, :, :, 0]
    nw = nw / nw.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    return nw, nw @ R[0]


def render_normal_shaded(V, F, cn, fopen, d, res=900, dev="cuda:0"):
    frag, R, _ = _raster(V, F, d, dev, res)
    nw, nc = _pixel_normals(frag, R, cn, fopen, dev)
    col = 0.55 * (0.5 * (nw + 1.0)) + 0.45
    img = col * (0.72 + 0.28 * (-nc[..., 2]).clamp(0, 1)[..., None])
    valid = (frag.pix_to_face[0, :, :, 0] >= 0)[..., None]
    return torch.where(valid, img, torch.ones_like(img)).clamp(0, 1).cpu().numpy()


def render_heat(V, F, cn, fopen, d, colors, res=900, dev="cuda:0"):
    """Per-vertex colors with light shading on a white background."""
    from pytorch3d.renderer.mesh.utils import interpolate_face_attributes
    frag, R, Ft = _raster(V, F, d, dev, res)
    _, nc = _pixel_normals(frag, R, cn, fopen, dev)
    c = torch.as_tensor(colors, dtype=torch.float32, device=dev)[Ft]
    base = interpolate_face_attributes(frag.pix_to_face, frag.bary_coords, c)[0, :, :, 0]
    img = base * (0.78 + 0.22 * (-nc[..., 2]).clamp(0, 1)[..., None])
    valid = (frag.pix_to_face[0, :, :, 0] >= 0)[..., None]
    return torch.where(valid, img, torch.ones_like(img)).clamp(0, 1).cpu().numpy()


def normal_map_img(nm, valid):
    """Camera-frame normals in tangent-space colors (R = right, G = up, B = towards the camera)."""
    n = np.stack([-nm[..., 0], nm[..., 1], -nm[..., 2]], -1)
    rgb = 0.5 * (n + 1.0)
    rgb[~valid] = NM_BG
    return rgb


def response_peaks(trace, valid, k=24, size=15):
    from scipy.ndimage import maximum_filter
    t = np.where(valid, trace, 0.0)
    pk = (t == maximum_filter(t, size=size)) & (t > 0)
    ys, xs = np.nonzero(pk)
    order = np.argsort(-t[ys, xs])[:k]
    return xs[order], ys[order]


def crop_box(mask, pad):
    ys, xs = np.nonzero(mask)
    return (max(ys.min() - pad, 0), min(ys.max() + pad, mask.shape[0]),
            max(xs.min() - pad, 0), min(xs.max() + pad, mask.shape[1]))


# ---------------------------------------------------------------- drawing
def draw_camera(ax, x, y, ang, s, color="#6e6e6e", zorder=3):
    from matplotlib.patches import Polygon
    from matplotlib.transforms import Affine2D
    body = np.array([[-0.55, -0.4], [0.35, -0.4], [0.35, 0.4], [-0.55, 0.4]])
    lens = np.array([[0.35, -0.18], [0.75, -0.32], [0.75, 0.32], [0.35, 0.18]])
    tr = Affine2D().scale(s).rotate(ang).translate(x, y) + ax.transData
    for poly in (body, lens):
        ax.add_patch(Polygon(poly, closed=True, facecolor="#ececec", edgecolor=color, linewidth=0.7,
                             transform=tr, zorder=zorder))


def draw_sphere(ax, dirs, elev=18, azim=-55):
    u, v = np.mgrid[0:2 * np.pi:80j, 0:np.pi:40j]
    X, Y, Z = np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)
    rgb = LightSource(azdeg=315, altdeg=40).shade(
        Z, cmap=LinearSegmentedColormap.from_list("s", ["#cdd8e8", "#f5f8fc"]), blend_mode="soft")
    ax.computed_zorder = False
    ax.plot_surface(X, Y, Z, facecolors=rgb, linewidth=0, shade=False, zorder=1)
    e, a_ = np.radians(elev), np.radians(azim)
    view = np.array([np.cos(e) * np.cos(a_), np.cos(e) * np.sin(a_), np.sin(e)])
    t = np.linspace(0, 2 * np.pi, 160)
    curves = [np.stack([np.cos(np.radians(la)) * np.cos(t), np.cos(np.radians(la)) * np.sin(t),
                        np.full_like(t, np.sin(np.radians(la)))], 1) for la in np.linspace(-60, 60, 5)]
    curves += [np.stack([np.cos(t) * np.cos(lo), np.cos(t) * np.sin(lo), np.sin(t)], 1)
               for lo in np.linspace(0, np.pi, 7)[:-1]]
    for p in curves:
        p = p.copy()
        p[p @ view < 0] = np.nan
        ax.plot(*p.T, color="#b7c4d6", lw=0.4, zorder=2)
    front = dirs @ view > 0
    ax.scatter(*(1.01 * dirs[front]).T, s=6, c="#1f2d4d", depthshade=False, linewidths=0, zorder=3)
    ax.text2D(0.5, 0.02, r"$S^2$", transform=ax.transAxes, ha="center", va="top", fontsize=11)
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)
    ax.set_axis_off()
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=elev, azim=azim)


def draw_patch(ax, k1=1.3, k2=0.45):
    u = np.linspace(-1, 1, 41)
    X, Y = np.meshgrid(u, u)

    def zf(x, y):
        return -0.33 * (k1 * x ** 2 + k2 * y ** 2)

    Z = zf(X, Y)
    rgb = LightSource(azdeg=225, altdeg=55).shade(
        Z, cmap=LinearSegmentedColormap.from_list("p", ["#aebfd8", "#e6edf7"]), vert_exag=2.0, blend_mode="soft")
    ax.computed_zorder = False
    ax.plot_surface(X, Y, Z, facecolors=rgb, linewidth=0, rstride=1, cstride=1, shade=False, zorder=1)
    for g in np.linspace(-1, 1, 9):
        ax.plot(u, np.full_like(u, g), zf(u, g), color=GRID_BLUE, lw=0.3, zorder=2)
        ax.plot(np.full_like(u, g), u, zf(g, u), color=GRID_BLUE, lw=0.3, zorder=2)
    t = np.linspace(0, 2 * np.pi, 60)
    cx, cy = 0.32 * np.cos(t), 0.32 * np.sin(t)
    ax.plot(cx, cy, zf(cx, cy) + 0.01, color="#333", lw=0.7, zorder=3)
    kw = dict(arrow_length_ratio=0.22, linewidth=1.5, zorder=5)
    ax.quiver(0, 0, 0, 0, 0, 0.85, color="k", **kw)
    s = np.linspace(0, 0.62, 20)
    ax.plot(s, 0 * s, zf(s, 0) + 0.01, color=RED, lw=1.5, zorder=5)
    ax.quiver(0.55, 0, zf(0.55, 0), 0.12, 0, -0.33 * k1 * 2 * 0.55 * 0.12, color=RED, **kw)
    ax.plot(0 * s, s, zf(0, s) + 0.01, color=BLUE, lw=1.5, zorder=5)
    ax.quiver(0, 0.55, zf(0, 0.55), 0, 0.12, -0.33 * k2 * 2 * 0.55 * 0.12, color=BLUE, **kw)
    ax.text(0.04, 0, 0.92, r"$n$", fontsize=10)
    ax.text(0.72, -0.08, -0.32, r"$\kappa_1$", color=RED, fontsize=10)
    ax.text(-0.25, 0.85, 0.0, r"$\kappa_2$", color=BLUE, fontsize=10)
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-0.9, 0.9)
    ax.set_axis_off()
    ax.view_init(elev=22, azim=-62)
    ax.set_box_aspect((1, 1, 0.75), zoom=1.2)


def framed(fig, rect, img):
    sh = fig.add_axes([rect[0] + 0.004, rect[1] - 0.008, rect[2], rect[3]])
    sh.set_facecolor("#c4c4c4"); sh.set_xticks([]); sh.set_yticks([])
    for sp in sh.spines.values():
        sp.set_visible(False)
    a = fig.add_axes(rect)
    a.imshow(img, aspect="auto")
    a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values():
        sp.set_edgecolor("#222"); sp.set_linewidth(1.0)
    return a


def _projector(view):
    from pytorch3d.renderer import look_at_view_transform
    up = (0.0, 0.0, 1.0) if abs(view[1]) > 0.95 else (0.0, 1.0, 0.0)
    R, T = look_at_view_transform(eye=torch.as_tensor(2.0 * view[None], dtype=torch.float32), at=((0, 0, 0),), up=(up,))
    R, T = R[0].numpy().astype(float), T[0].numpy().astype(float)

    def proj(p):                                      # world -> screen, same orientation as the rendered image
        q = np.asarray(p) @ R + T
        return np.stack([-q[..., 0], q[..., 1]], -1), q[..., 2]
    return proj, T


def draw_camera_sphere(ax, V, F, cn, fopen, view, dirs, dev, radius=1.15, axis_len=0.085):
    """Object and camera frames on a sphere, all projected with the camera of the object image."""
    from pytorch3d.renderer import look_at_view_transform
    from scipy.spatial import ConvexHull

    img = render_normal_shaded(V, F, cn, fopen, view, res=700, dev=dev)
    rgba = np.concatenate([img, (img < 0.999).any(-1, keepdims=True).astype(float)], -1)
    proj, T = _projector(view)
    pos = radius * dirs
    xy, depth = proj(pos)
    behind = depth > T[2]
    hull = ConvexHull(dirs)
    edges = {tuple(sorted(e)) for sim in hull.simplices for e in ((sim[0], sim[1]), (sim[1], sim[2]), (sim[0], sim[2]))}

    def draw_cams(sel, z):
        for i, j in edges:
            if sel[i] and sel[j]:
                ax.plot(*xy[[i, j]].T, color="#d5d9e0", lw=0.3, zorder=z)
        for k in np.nonzero(sel)[0]:
            Rk, _ = look_at_view_transform(eye=torch.as_tensor(pos[k][None], dtype=torch.float32), at=((0, 0, 0),),
                                           up=((0.0, 0.0, 1.0) if abs(dirs[k][1]) > 0.95 else (0.0, 1.0, 0.0),))
            Rk = Rk[0].numpy()
            for col, axis in zip(("#d62728", "#2ca02c", "#1f5fbf"), Rk.T):   # camera x / y / z
                seg, _ = proj(np.stack([pos[k], pos[k] + axis_len * axis]))
                ax.plot(*seg.T, color=col, lw=0.7, zorder=z + 0.1, solid_capstyle="round")
            ax.plot(*xy[k], "o", ms=1.8, color="#1b1b1b", zorder=z + 0.2)

    draw_cams(behind, 1)
    ax.imshow(rgba, extent=(-0.55, 0.55, -0.55, 0.55), zorder=5)
    draw_cams(~behind, 6)
    lim = radius * 1.08
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_axis_off()


def draw_sphere_cameras(ax, V, F, cn, fopen, view, dirs, dev, radius=0.78, icon=0.075, res=900):
    """Object with cameras spread uniformly on a sphere; cameras behind the object are lighter and drawn below it."""
    img = render_normal_shaded(V, F, cn, fopen, view, res=res, dev=dev)
    rgba = np.concatenate([img, (img < 0.999).any(-1, keepdims=True).astype(float)], -1)
    proj, T = _projector(view)
    edge_c = "#b5b5b5"
    ax.add_patch(matplotlib.patches.Circle((0, 0), radius, fill=False, edgecolor=edge_c, linewidth=0.8, zorder=1))
    t = np.linspace(0, 2 * np.pi, 361)
    for u, v in ((np.array([1.0, 0, 0]), np.array([0, 0, 1.0])), (np.array([0, 1.0, 0]), np.array([0, 0, 1.0]))):
        xy, z = proj(radius * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * v))
        front = z <= T[2]
        for sel, ls, zo in ((~front, (0, (2, 2)), 1), (front, "-", 6)):
            pts = np.where(sel[:, None], xy, np.nan)
            ax.plot(*pts.T, color=edge_c, lw=0.5, ls=ls, zorder=zo)
    ax.imshow(rgba, extent=(-0.55, 0.55, -0.55, 0.55), zorder=5)
    xy, z = proj(radius * dirs)
    f = np.clip((T[2] - z) / radius, -1, 1)              # +1 facing the viewer, -1 behind
    for k in np.argsort(-z):
        g = (1 - f[k]) / 2
        edge = tuple(np.array([0.36, 0.36, 0.36]) * (1 - g) + np.array([0.76, 0.76, 0.76]) * g)
        ang = np.arctan2(-xy[k, 1], -xy[k, 0])
        draw_camera(ax, xy[k, 0], xy[k, 1], ang, s=icon * (0.8 + 0.25 * f[k]), color=edge,
                    zorder=(7 if f[k] > 0 else 2))
    lim = radius * 1.12
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_axis_off()


def response_overlay(nmap, trace, valid, lo_q=75, hi_q=99.5):
    """Gray shading with the trace response overlaid in inferno by strength."""
    shade = 0.28 + 0.42 * np.clip(-nmap[..., 2], 0, 1)
    base = np.repeat(shade[..., None], 3, -1)
    t = np.log1p(trace / np.median(trace[valid & (trace > 0)]))
    lo, hi = np.percentile(t[valid], [lo_q, hi_q])
    a = np.clip((t - lo) / (hi - lo + 1e-12), 0, 1)
    col = plt.get_cmap("inferno")(0.45 + 0.55 * a)[..., :3]
    alpha = (0.95 * a ** 1.3)[..., None]
    img = base * (1 - alpha) + col * alpha
    img[~valid] = 1.0
    y0, y1, x0, x1 = crop_box(valid, 12)
    return img[y0:y1, x0:x1]


# ---------------------------------------------------------------- main
def main():
    args = parse_args()
    dev = args.device
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    V, F, cn, fopen = prepare_mesh(shapenet_path(args.shapenet_root, *MODEL), dev)

    maps = aggregate(V, F, cn, SHOW_DIRS, image_size=args.res, pre_sigma_world=args.scale,
                     face_open=fopen, device=dev, return_maps=3)["maps"]
    rho = aggregate(V, F, cn, fibonacci_dirs(args.views), image_size=args.res, pre_sigma_world=args.scale,
                    face_open=fopen, device=dev)["rho"]
    ok = np.isfinite(rho)
    lr = np.log1p(np.where(ok, rho, 0) / np.median(rho[ok & (rho > 0)]))
    lo, hi = np.percentile(lr[ok], [5, 99.5])
    colors = plt.get_cmap("jet")(np.clip((lr - lo) / (hi - lo), 0, 1))[:, :3]
    colors[~ok] = 0.8

    hero = render_normal_shaded(V, F, cn, fopen, HERO_DIR, dev=dev)
    heat = render_heat(V, F, cn, fopen, HERO_DIR, colors, dev=dev)
    y0, y1, x0, x1 = crop_box((hero < 0.999).any(-1), 20)
    heat_c = heat[y0:y1, x0:x1]
    # three normal maps with one zoom and one crop size, matching the aspect of their boxes
    thumb_rect_wh = (0.135 * 7.4, 0.25 * 3.1)
    aspect = thumb_rect_wh[0] / thumb_rect_wh[1]
    half_h = 0
    for i in range(3):
        ys_, xs_ = np.nonzero(maps["valid"][i])
        half_h = max(half_h, (ys_.max() - ys_.min()) / 2, (xs_.max() - xs_.min()) / 2 / aspect)
    half_h = int(half_h * 1.08) + 6
    half_w = int(round(half_h * aspect))
    thumbs = []
    for i in range(3):
        vm = maps["valid"][i]
        xs, ys = response_peaks(maps["trace"][i], vm)
        img = normal_map_img(maps["normal"][i], vm)
        ys_, xs_ = np.nonzero(vm)
        cy_, cx_ = int((ys_.min() + ys_.max()) / 2), int((xs_.min() + xs_.max()) / 2)
        pad = max(half_h, half_w)
        big = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), constant_values=0)
        bigv = np.pad(vm, pad, constant_values=False)
        big[~bigv] = NM_BG
        y0, x0 = cy_ + pad - half_h, cx_ + pad - half_w
        sl = (slice(y0, y0 + 2 * half_h), slice(x0, x0 + 2 * half_w))
        thumbs.append((big[sl], xs + pad - x0, ys + pad - y0))

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(7.4, 3.1))
    ax = fig.add_axes([0.0, 0.14, 0.27, 0.84])
    draw_sphere_cameras(ax, V, F, cn, fopen, HERO_DIR, fibonacci_dirs(args.cam_views), dev,
                        radius=args.cam_radius, icon=args.cam_icon)
    for i, (img, xs, ys) in enumerate(thumbs):
        a1 = framed(fig, [0.29 + 0.012 * (i % 2), 0.70 - 0.285 * i, thumb_rect_wh[0] / 7.4, thumb_rect_wh[1] / 3.1], img)
        a1.scatter(xs, ys, s=9, facecolors="none", edgecolors="#e0242a", linewidths=0.7)
    axs = fig.add_axes([0.46, 0.25, 0.15, 0.6], projection="3d")
    draw_sphere(axs, fibonacci_dirs(args.views))
    axh = fig.add_axes([0.62, 0.18, 0.2, 0.75]); axh.imshow(heat_c); axh.set_axis_off()
    axp = fig.add_axes([0.815, 0.15, 0.185, 0.8], projection="3d"); draw_patch(axp)

    def arrow(x0, y0, x1, y1):
        fig.patches.append(matplotlib.patches.FancyArrowPatch(
            (x0, y0), (x1, y1), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=9,
            linewidth=0.9, color="k"))
    arrow(0.437, 0.80, 0.477, 0.63); arrow(0.444, 0.55, 0.479, 0.55); arrow(0.437, 0.30, 0.477, 0.47)
    arrow(0.607, 0.55, 0.637, 0.55); arrow(0.815, 0.55, 0.842, 0.55)
    for x, txt in ((0.21, "(a)"), (0.535, "(b)"), (0.72, "(c)"), (0.91, "(d)")):
        fig.text(x, 0.03, txt, ha="center", fontsize=11)
    fig.savefig(out / "fig_overview.pdf", bbox_inches="tight")

    fig2 = plt.figure(figsize=(7.0, 2.9))
    draw_camera_sphere(fig2.add_axes([0.0, 0.0, 0.46, 1.0]), V, F, cn, fopen, HERO_DIR, fibonacci_dirs(120), dev)
    # the single-view response without smoothing before differentiation
    m2 = aggregate(V, F, cn, FRONT_DIR[None], image_size=768, pre_sigma_world=0.0,
                   face_open=fopen, device=dev, return_maps=1)["maps"]
    ax2 = fig2.add_axes([0.5, 0.05, 0.5, 0.9])
    ax2.imshow(response_overlay(m2["normal"][0], m2["trace"][0], m2["valid"][0]))
    ax2.set_axis_off()
    fig2.savefig(out / "fig_views_response.pdf", bbox_inches="tight")
    print("wrote", out / "fig_overview.pdf", out / "fig_views_response.pdf")


if __name__ == "__main__":
    main()
