"""Multi-view aggregation of the normal-map structure tensor.

For each view, the renderer interpolates the given normals across every triangle, takes
central differences of the normal map, forms the 2x2 structure tensor of the image-plane
channels, smooths it with a normalized Gaussian, and converts the gradients to physical
units. Differences across the silhouette or across occluding edges are left out. The
per-pixel responses are then splatted to the vertices with barycentric weights and averaged
over the views in which each vertex is visible.

Each assumption of the theorem has a switch:
    projection   "ortho" (A1) or "persp"
    channels     "proj2" (the two image-plane channels, A3) or "full3"
    metric       "surface" (gradients per unit surface length, A4) or "image" (per pixel)
    view_weight  "uniform" (each visible view counts once) or "area" (weight by covered pixels)
Views with cos(theta) < cos_min are discarded; the constant for uniform views then becomes
cap_constant(cos_min) instead of 2/3.
"""

from __future__ import annotations

import math
from typing import Dict

import numpy as np

__all__ = ["fibonacci_dirs", "random_dirs", "cap_constant", "gaussian_blur", "aggregate"]


def fibonacci_dirs(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    z = 1.0 - 2.0 * i / n
    phi = math.pi * (3.0 - math.sqrt(5.0)) * i
    r = np.sqrt(1.0 - z * z)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def random_dirs(n: int, seed: int) -> np.ndarray:
    d = np.random.default_rng(seed).normal(size=(n, 3))
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def cap_constant(cos_min: float) -> float:
    """E[tr P_d W P_d] / tr W for directions uniform on the cap {cos(theta) >= cos_min}."""
    ec2 = (1.0 + cos_min + cos_min ** 2) / 3.0
    return 0.5 * (1.0 + ec2)


def gaussian_blur(x, sigma: float):
    """Separable Gaussian blur of a (B,H,W) tensor with replicate padding."""
    import torch
    import torch.nn.functional as F

    if float(sigma) <= 0.0:
        return x
    radius = max(int(math.ceil(3.0 * float(sigma))), 1)
    t = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kernel = torch.exp(-0.5 * (t / float(sigma)) ** 2)
    kernel = kernel / kernel.sum().clamp_min(1e-12)
    kx = kernel.view(1, 1, 1, -1)
    ky = kernel.view(1, 1, -1, 1)
    x4 = x[:, None, :, :]
    x4 = F.pad(x4, (radius, radius, 0, 0), mode="replicate")
    x4 = F.conv2d(x4, kx)
    x4 = F.pad(x4, (0, 0, radius, radius), mode="replicate")
    x4 = F.conv2d(x4, ky)
    return x4[:, 0]


def aggregate(verts: np.ndarray, faces: np.ndarray, vnormals: np.ndarray, dirs: np.ndarray, *,
              image_size: int = 512, extent: float = 0.6, sigma_px: float = 1.0,
              metric: str = "surface", channels: str = "proj2", view_weight: str = "uniform",
              cos_min: float = 0.1, device: str = "cuda:0", chunk: int = 8,
              projection: str = "ortho", cam_dist: float = 2.0, persp_scale: str = "depth",
              harris_k: float = 0.04, pre_sigma_world=0.0,
              extra_scores=None, face_open: np.ndarray | None = None,
              per_view_idx: np.ndarray | None = None, return_maps: int = 0) -> Dict[str, np.ndarray]:
    """Aggregate the per-view responses at every vertex.

    Args:
        vnormals: (V,3) vertex normals or (F,3,3) corner normals.
        dirs: (L,3) unit directions from the object to the cameras.
        face_open: (F,) faces of thin shells; their normals are flipped towards each camera.
        pre_sigma_world: Gaussian smoothing of the normal map before differentiation, in world
            units. A sequence gives one trace response per scale from a single rasterization.
        extra_scores: f(nmap, valid, zbuf) -> (E,B,H,W), further per-pixel responses aggregated
            with the same views and masks.
        per_view_idx: vertices for which the single-view trace responses are returned.
        return_maps: number of views whose normal, trace and valid maps are returned.

    Returns a dict with
        rho, rho_det, rho_harris  aggregated trace, determinant and Harris responses
        rho_scales                (S,V) trace response per smoothing scale
        rho_extra                 (E,V) aggregated extra responses
        sigma2                    (V,3,3) second moment E[d d^T] of the visible views
        n_views                   number of visible views per vertex
        per_view                  (S,L,P) single-view trace responses, NaN where not visible
        maps                      per-view maps (see return_maps)
    """
    import torch
    from pytorch3d.renderer import FoVOrthographicCameras, FoVPerspectiveCameras, look_at_view_transform
    from pytorch3d.renderer.mesh.utils import interpolate_face_attributes
    from pytorch3d.structures import Meshes

    from nhso.raster import raster_settings, rasterize

    assert metric in ("surface", "image") and channels in ("proj2", "full3")
    assert view_weight in ("uniform", "area") and projection in ("ortho", "persp")
    assert persp_scale in ("depth", "center")
    dev = torch.device(device)
    V = torch.as_tensor(verts, dtype=torch.float32, device=dev)
    Fc = torch.as_tensor(faces, dtype=torch.int64, device=dev)
    Nw = torch.as_tensor(vnormals, dtype=torch.float32, device=dev)
    corner = Nw.dim() == 3
    fopen = torch.as_tensor(face_open, dtype=torch.bool, device=dev) if face_open is not None else None
    nv, nf = V.shape[0], Fc.shape[0]
    mesh = Meshes(verts=[V], faces=[Fc])
    pix = 2.0 * extent / image_size
    half_fov = math.atan(extent / (cam_dist - extent))         # frames the object at the nearest depth
    pix_per_depth = 2.0 * math.tan(half_fov) / image_size      # perspective pixel size = z * pix_per_depth

    def cams_for(ds: np.ndarray):
        d = torch.as_tensor(ds, dtype=torch.float32, device=dev)
        up = torch.tensor([0.0, 1.0, 0.0], device=dev).expand(len(ds), 3).clone()
        polar = d[:, 1].abs() > 0.95
        up[polar] = torch.tensor([0.0, 0.0, 1.0], device=dev)
        R, T = look_at_view_transform(eye=cam_dist * d, at=((0.0, 0.0, 0.0),), up=up, device=dev)
        if projection == "persp":
            return FoVPerspectiveCameras(R=R, T=T, fov=2.0 * half_fov, degrees=False,
                                         znear=0.05, zfar=cam_dist + 2.0, device=dev), R
        return FoVOrthographicCameras(R=R, T=T, min_x=-extent, max_x=extent, min_y=-extent,
                                      max_y=extent, znear=0.05, zfar=cam_dist + 2.0, device=dev), R

    settings = raster_settings((image_size, image_size), nf)
    chunk = min(chunk, max(1, int(4_000_000 // nf)))           # memory grows with bins x capacity x batch

    scales = [float(x) for x in pre_sigma_world] if np.ndim(pre_sigma_world) else [float(pre_sigma_world)]
    n_extra = 0
    s_acc = None                                                # (3+E, V): trace, det, harris, extra
    w_acc = torch.zeros(nv, dtype=torch.float64, device=dev)
    sig_acc = torch.zeros(nv, 3, 3, dtype=torch.float64, device=dev)
    n_vis = torch.zeros(nv, dtype=torch.float64, device=dev)
    pv_idx = torch.as_tensor(per_view_idx, dtype=torch.long, device=dev) if per_view_idx is not None else None
    pv_rows = []
    map_rows = {"normal": [], "trace": [], "valid": []}

    with torch.no_grad():
        for st in range(0, len(dirs), chunk):
            ds = dirs[st:st + chunk]
            b = len(ds)
            cams, R = cams_for(ds)
            frag = rasterize(mesh.extend(b), cams, settings)
            p2f = frag.pix_to_face[..., 0]                       # (B,H,W)
            valid = p2f >= 0
            # camera-frame normals; PyTorch3D uses X_view = X_world @ R
            fn = Nw if corner else Nw[Fc]                         # (F,3,3)
            fn_b = torch.einsum("fkc,bcq->bfkq", fn, R)
            if fopen is not None:
                # thin shells: a face whose normal points away from the camera is flipped
                back = fn_b.mean(2)[..., 2] > 0
                flip = back & fopen[None]
                fn_b = torch.where(flip[..., None, None], -fn_b, fn_b)
            fn_b = fn_b.reshape(b * nf, 3, 3)
            nmap = interpolate_face_attributes(frag.pix_to_face, frag.bary_coords, fn_b)[..., 0, :]
            nmap = nmap / nmap.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            # the camera looks along +Z_view, so a normal facing the camera has negative z
            cos = (-nmap[..., 2]).clamp(min=0.0)
            ok = valid & (cos >= cos_min)

            okx = torch.zeros_like(ok)
            oky = torch.zeros_like(ok)
            okx[:, :, 1:-1] = valid[:, :, 2:] & valid[:, :, :-2]
            oky[:, 1:-1, :] = valid[:, 2:, :] & valid[:, :-2, :]
            # occluding edges: the depth jump over two pixels must stay close to the one
            # predicted by the normal of the pixel
            z = frag.zbuf[..., 0]
            if projection == "persp":
                pixmap = z.clamp_min(1e-6) * pix_per_depth if persp_scale == "depth" \
                    else torch.full_like(z, cam_dist * pix_per_depth)
            else:
                pixmap = torch.full_like(z, pix)
            nz = (-nmap[..., 2]).abs().clamp_min(1e-3)
            dzx = torch.zeros_like(z)
            dzy = torch.zeros_like(z)
            dzx[:, :, 1:-1] = (z[:, :, 2:] - z[:, :, :-2]).abs()
            dzy[:, 1:-1, :] = (z[:, 2:, :] - z[:, :-2, :]).abs()
            pz = z.clamp_min(1e-6) * pix_per_depth if projection == "persp" else pixmap
            okx &= dzx <= 2.0 * pz * (1.5 * nmap[..., 0].abs() / nz + 1.0)
            oky &= dzy <= 2.0 * pz * (1.5 * nmap[..., 1].abs() / nz + 1.0)
            m = (ok & okx & oky).float()
            p2 = pixmap ** 2
            if sigma_px > 0:
                norm = gaussian_blur(m, sigma_px).clamp_min(1e-6)

            per_scale = []
            nmap0 = nmap
            for si, sc_w in enumerate(scales):
                nm = nmap0
                if sc_w > 0:
                    # normalized convolution inside the foreground
                    vm = valid.float()
                    sp = sc_w / pix
                    den = gaussian_blur(vm, sp).clamp_min(1e-6)
                    nm = torch.stack([gaussian_blur(nmap0[..., i] * vm, sp) / den for i in range(3)], -1)
                    nm = nm / nm.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                    nm = torch.where(valid[..., None], nm, torch.zeros_like(nm))
                ch = nm[..., :2] if channels == "proj2" else nm
                gx = torch.zeros_like(ch)
                gy = torch.zeros_like(ch)
                gx[:, :, 1:-1] = 0.5 * (ch[:, :, 2:] - ch[:, :, :-2])
                gy[:, 1:-1, :] = 0.5 * (ch[:, 2:, :] - ch[:, :-2, :])
                a = (gx * gx).sum(-1) * m
                bb = (gx * gy).sum(-1) * m
                c = (gy * gy).sum(-1) * m
                if sigma_px > 0:
                    a, bb, c = (gaussian_blur(t, sigma_px) / norm for t in (a, bb, c))
                det = a * c - bb * bb
                if metric == "surface":
                    # surface-length metric: T_s = J^T T_img J with J J^T = I - n2 n2^T
                    nx, ny = nm[..., 0], nm[..., 1]
                    score = (1 - nx * nx) * a - 2 * nx * ny * bb + (1 - ny * ny) * c
                    det = det * nm[..., 2] ** 2
                else:
                    score = a + c
                score = (score / p2) * m
                if si == 0:
                    det = (det / p2 ** 2) * m
                    per_scale += [score, det, det - harris_k * score * score]
                else:
                    per_scale.append(score)
            scores = torch.stack(per_scale, 0)       # (3 + S-1, B,H,W)
            if extra_scores is not None:
                ex = extra_scores(nmap, valid, z)
                n_extra = ex.shape[0]
                scores = torch.cat([scores, ex.to(scores.dtype) * m], 0)
            if s_acc is None:
                s_acc = torch.zeros(scores.shape[0], nv, dtype=torch.float64, device=dev)

            if return_maps and sum(len(x) for x in map_rows["trace"]) < return_maps:
                map_rows["normal"].append(nmap.cpu().numpy())
                map_rows["trace"].append(scores[0].cpu().numpy())
                map_rows["valid"].append(valid.cpu().numpy())
            flat = m.reshape(-1) > 0
            if not bool(flat.any()):
                continue
            fid = torch.remainder(p2f.reshape(-1)[flat], nf)
            view = torch.div(p2f.reshape(-1)[flat], nf, rounding_mode="floor")
            bary = frag.bary_coords[..., 0, :].reshape(-1, 3)[flat].double()
            nr = scores.shape[0]
            sc = scores.reshape(nr, -1)[:, flat].double()         # (R,P)
            vid = Fc[fid]                                         # (P,3)
            key = (view[:, None] * nv + vid).reshape(-1)          # one cell per (view, vertex)
            ws = torch.zeros(b * nv, dtype=torch.float64, device=dev)
            ws.scatter_add_(0, key, bary.reshape(-1))
            ss = torch.zeros(nr, b * nv, dtype=torch.float64, device=dev)
            for r in range(nr):
                ss[r].scatter_add_(0, key, (bary * sc[r][:, None]).reshape(-1))
            ws, ss = ws.view(b, nv), ss.view(nr, b, nv)
            seen = ws > 1e-9
            if pv_idx is not None:
                layers = [0] + list(range(3, 3 + len(scales) - 1))   # trace layer of every scale
                pv = ss[layers][:, :, pv_idx] / ws[None, :, pv_idx].clamp_min(1e-12)
                pv_rows.append(torch.where(seen[None, :, pv_idx], pv, torch.full_like(pv, float("nan"))).float().cpu())
            if view_weight == "uniform":
                s_acc += torch.where(seen, ss / ws.clamp_min(1e-12), torch.zeros_like(ss)).sum(1)
                w_acc += seen.double().sum(0)
            else:
                s_acc += ss.sum(1)
                w_acc += ws.sum(0)
            n_vis += seen.double().sum(0)
            dd = torch.as_tensor(ds, dtype=torch.float64, device=dev)
            sig_acc += torch.einsum("bv,bi,bj->vij", seen.double(), dd, dd)

    rho = torch.where(w_acc > 0, s_acc / w_acc.clamp_min(1e-12), torch.full_like(s_acc, float("nan")))
    sig = sig_acc / n_vis.clamp_min(1.0)[:, None, None]
    ns = len(scales)
    out = {"rho": rho[0].cpu().numpy(), "rho_det": rho[1].cpu().numpy(),
           "rho_harris": rho[2].cpu().numpy(), "sigma2": sig.cpu().numpy(),
           "n_views": n_vis.cpu().numpy(),
           "rho_scales": torch.cat([rho[:1], rho[3:3 + ns - 1]], 0).cpu().numpy()}
    if n_extra:
        out["rho_extra"] = rho[3 + ns - 1:].cpu().numpy()
    if return_maps:
        out["maps"] = {k: np.concatenate(v)[:return_maps] for k, v in map_rows.items()}
    if pv_idx is not None:
        out["per_view"] = torch.cat(pv_rows, 1).numpy() if pv_rows else np.zeros((ns, 0, len(per_view_idx)), np.float32)
    return out
