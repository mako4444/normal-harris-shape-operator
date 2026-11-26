"""Cameras on a Fibonacci lattice around the origin (used by the mesh repair and the flat-normal renderer)."""

from __future__ import annotations

import math

import torch
from pytorch3d.renderer import FoVOrthographicCameras, PerspectiveCameras, look_at_view_transform

__all__ = ["lattice_dirs", "lattice_cameras"]


def lattice_dirs(n: int, device) -> torch.Tensor:
    """(n,3) unit directions on a Fibonacci lattice with the y axis as pole."""
    if n <= 1:
        return torch.tensor([[0.0, 0.0, 1.0]], device=device, dtype=torch.float32)
    i = torch.arange(n, device=device, dtype=torch.float32)
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    golden_angle = 2.0 * math.pi * (1.0 - 1.0 / phi)
    y = 1.0 - 2.0 * (i + 0.5) / n
    r = torch.sqrt(torch.clamp(1.0 - y * y, min=0.0))
    theta = golden_angle * i
    dirs = torch.stack([r * torch.cos(theta), y, r * torch.sin(theta)], dim=1)
    return dirs / torch.norm(dirs, dim=1, keepdim=True).clamp_min(1e-6)


def lattice_cameras(centers: torch.Tensor, image_size: int, fov_deg: float, cam_dist: float,
                    projection: str = "persp"):
    """Cameras at `centers` looking at the origin.

    Perspective cameras use pixel intrinsics with the given vertical field of view. Orthographic
    cameras cover the same extent as the perspective camera in the plane through the origin.
    """
    device = centers.device
    n = centers.shape[0]
    C = centers.to(dtype=torch.float32)
    at = torch.zeros_like(C)
    up0 = torch.tensor([0.0, 1.0, 0.0], device=device)[None, :].repeat(n, 1)
    alt_up = torch.tensor([0.0, 0.0, 1.0], device=device)[None, :].repeat(n, 1)
    view_dir = at - C
    view_dir = view_dir / torch.norm(view_dir, dim=1, keepdim=True).clamp_min(1e-6)
    dot = torch.abs((view_dir * up0).sum(dim=1, keepdim=True))
    up = torch.where(dot > 0.95, alt_up, up0)
    R, T = look_at_view_transform(eye=C, at=at, up=up, device=device)

    H = W = int(image_size)
    if projection == "persp":
        cx, cy = 0.5 * (W - 1), 0.5 * (H - 1)
        fy = 0.5 * (H - 1) / math.tan(0.5 * math.radians(float(fov_deg)))
        return PerspectiveCameras(
            R=R, T=T,
            focal_length=torch.tensor([[fy, fy]], device=device, dtype=torch.float32).repeat(n, 1),
            principal_point=torch.tensor([[cx, cy]], device=device, dtype=torch.float32).repeat(n, 1),
            image_size=torch.tensor([[H, W]], device=device, dtype=torch.float32).repeat(n, 1),
            in_ndc=False, device=device)
    half = float(cam_dist) * math.tan(0.5 * math.radians(float(fov_deg)))
    return FoVOrthographicCameras(R=R, T=T, znear=0.01, zfar=float(cam_dist) * 4.0,
                                  max_y=half, min_y=-half, max_x=half, min_x=-half, device=device)
