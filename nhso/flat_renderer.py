"""A simpler multi-view renderer, used for the last column of the Experiment 1 table.

It differs from `nhso.aggregate.aggregate` in four ways: flat face normals (flipped towards the
camera), gradients per unit pixel length, views weighted by the pixels a vertex covers, and
finite differences that are not masked at occluding contours.
"""

from __future__ import annotations

import numpy as np

__all__ = ["flat_normal_aggregate"]


def _structure_trace(normal_map, valid, sigma: float, channels: str):
    import torch

    from nhso.aggregate import gaussian_blur

    gx = torch.zeros_like(normal_map)
    gy = torch.zeros_like(normal_map)
    gx[:, :, 1:-1, :] = 0.5 * (normal_map[:, :, 2:, :] - normal_map[:, :, :-2, :])
    gy[:, 1:-1, :, :] = 0.5 * (normal_map[:, 2:, :, :] - normal_map[:, :-2, :, :])
    if channels == "proj2":
        gx, gy = gx[..., :2], gy[..., :2]
    a = torch.sum(gx * gx, dim=-1)
    c = torch.sum(gy * gy, dim=-1)
    if float(sigma) > 0.0:
        a = gaussian_blur(a, float(sigma))
        c = gaussian_blur(c, float(sigma))
    trace = a + c
    return torch.where(valid, trace, torch.zeros_like(trace))


def flat_normal_aggregate(vertices: np.ndarray, faces: np.ndarray, num_views: int, image_size: int,
                          sigma: float = 1.0, device: str = "cuda:0", view_chunk: int = 16,
                          projection: str = "ortho", channels: str = "proj2") -> np.ndarray:
    """Per-vertex trace response aggregated over `num_views` lattice views."""
    import torch
    from pytorch3d.renderer import MeshRasterizer, RasterizationSettings
    from pytorch3d.renderer.mesh.utils import interpolate_face_attributes
    from pytorch3d.structures import Meshes

    from nhso.cameras import lattice_cameras, lattice_dirs

    dev = torch.device(device)
    verts_t = torch.from_numpy(vertices.astype(np.float32)).to(dev)
    faces_t = torch.from_numpy(faces.astype(np.int64)).to(dev)
    mesh = Meshes(verts=[verts_t], faces=[faces_t])
    f_count = int(faces_t.shape[0])
    n_verts = int(verts_t.shape[0])

    tri = verts_t[faces_t]
    fnw = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=1)
    fnw = fnw / torch.linalg.norm(fnw, dim=1, keepdim=True).clamp_min(1e-12)

    cam_dist = 2.0
    cameras = lattice_cameras(lattice_dirs(num_views, dev) * cam_dist, image_size, 60.0, cam_dist, projection)
    camera_centers = cameras.get_camera_center()
    settings = RasterizationSettings(image_size=(int(image_size), int(image_size)), blur_radius=0.0,
                                     faces_per_pixel=1, perspective_correct=True, bin_size=0)

    accum = torch.zeros((n_verts,), device=dev, dtype=torch.float64)
    counts = torch.zeros((n_verts,), device=dev, dtype=torch.float64)
    with torch.no_grad():
        for start in range(0, int(num_views), view_chunk):
            end = min(start + view_chunk, int(num_views))
            bsz = end - start
            cam_idx = torch.arange(start, end, device=dev, dtype=torch.long)
            frag = MeshRasterizer(cameras=cameras[cam_idx], raster_settings=settings)(mesh.extend(bsz))
            pix_to_face = frag.pix_to_face[..., 0]
            bary = frag.bary_coords[..., 0, :]
            valid = pix_to_face >= 0
            if not bool(valid.any().item()):
                continue
            centers = camera_centers[cam_idx]
            cam_dirs = centers / torch.linalg.norm(centers, dim=1, keepdim=True).clamp_min(1e-12)
            nb = fnw[None, :, :].expand(bsz, -1, -1)
            dot = torch.sum(nb * cam_dirs[:, None, :], dim=-1, keepdim=True)
            nb = torch.where(dot < 0.0, -nb, nb)
            nb = torch.einsum("bfc,bcq->bfq", nb, cameras.R[cam_idx])
            nb = nb / torch.linalg.norm(nb, dim=-1, keepdim=True).clamp_min(1e-12)
            face_normals = nb.reshape(bsz * f_count, 1, 3).expand(-1, 3, -1).contiguous()
            nmap = interpolate_face_attributes(frag.pix_to_face, frag.bary_coords, face_normals).squeeze(3)
            nmap = nmap / torch.linalg.norm(nmap, dim=-1, keepdim=True).clamp_min(1e-12)
            nmap = torch.where(valid[..., None], nmap, torch.zeros_like(nmap))
            score = _structure_trace(nmap, valid, sigma, channels).to(torch.float64)

            flat_valid = valid.reshape(-1)
            orig_face = torch.remainder(pix_to_face.reshape(-1)[flat_valid], f_count)
            pix_bary = bary.reshape(-1, 3)[flat_valid].to(torch.float64)
            pix_score = score.reshape(-1)[flat_valid]
            pix_vids = faces_t[orig_face]
            for j in range(3):
                accum.scatter_add_(0, pix_vids[:, j], pix_score * pix_bary[:, j])
                counts.scatter_add_(0, pix_vids[:, j], pix_bary[:, j])

    score = accum / torch.clamp(counts, min=1.0)
    if bool((counts == 0).any().item()):
        seen = counts > 0
        fill = torch.median(score[seen]) if bool(seen.any().item()) else score.new_tensor(0.0)
        score = torch.where(seen, score, fill)
    return score.cpu().numpy().astype(np.float32)
