"""Rasterization settings.

Every mesh is rasterized with the bin capacity set to its number of faces, so that the
coarse-to-fine rasterizer of PyTorch3D cannot drop faces in a crowded bin.
"""

from __future__ import annotations

__all__ = ["raster_settings", "rasterize"]


def raster_settings(image_size, n_faces: int, perspective_correct: bool = False):
    from pytorch3d.renderer import RasterizationSettings
    return RasterizationSettings(image_size=image_size, blur_radius=0.0, faces_per_pixel=1,
                                 perspective_correct=perspective_correct,
                                 max_faces_per_bin=max(int(n_faces), 1))


def rasterize(meshes, cameras, settings):
    from pytorch3d.renderer import MeshRasterizer
    return MeshRasterizer(cameras=cameras, raster_settings=settings)(meshes)
