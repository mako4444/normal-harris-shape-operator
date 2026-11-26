"""Per-point regressors for the training-target experiment: DGCNN and PointNet++."""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["build_model", "DGCNNPartSeg", "PointNet2Seg"]


# ---------------------------------------------------------------- DGCNN
def knn(x, k):
    d = torch.cdist(x.transpose(1, 2), x.transpose(1, 2))
    return d.topk(k, dim=-1, largest=False).indices


def edge_feat(x, k, idx=None):
    b, c, n = x.shape
    idx = knn(x, k) if idx is None else idx
    base = torch.arange(b, device=x.device)[:, None, None] * n
    xt = x.transpose(1, 2).reshape(b * n, c)
    nb = xt[(idx + base).reshape(-1)].view(b, n, k, c)
    ctr = x.transpose(1, 2)[:, :, None, :].expand(-1, -1, k, -1)
    return torch.cat([nb - ctr, ctr], -1).permute(0, 3, 1, 2)   # (B,2C,N,k)


class DGCNNPartSeg(nn.Module):
    """DGCNN (Wang et al., 2019) in its part-segmentation configuration, without the class one-hot."""

    def __init__(self, cin=6, k=20):
        super().__init__()
        self.k = k

        def c2(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o), nn.LeakyReLU(0.2))

        def c1(i, o):
            return nn.Sequential(nn.Conv1d(i, o, 1, bias=False), nn.BatchNorm1d(o), nn.LeakyReLU(0.2))

        self.b1 = nn.Sequential(c2(2 * cin, 64), c2(64, 64))
        self.b2 = nn.Sequential(c2(128, 64), c2(64, 64))
        self.b3 = c2(128, 64)
        self.glob = c1(192, 1024)
        self.head = nn.Sequential(c1(192 + 1024, 256), nn.Dropout(0.5), c1(256, 256), nn.Dropout(0.5),
                                  c1(256, 128), nn.Conv1d(128, 1, 1))

    def forward(self, x):                                 # x: (B,C,N)
        idx = knn(x[:, :3], self.k)
        x1 = self.b1(edge_feat(x, self.k, idx)).max(-1).values
        x2 = self.b2(edge_feat(x1, self.k)).max(-1).values
        x3 = self.b3(edge_feat(x2, self.k)).max(-1).values
        f = torch.cat([x1, x2, x3], 1)
        g = self.glob(f).max(-1, keepdim=True).values.expand(-1, -1, f.shape[-1])
        return self.head(torch.cat([f, g], 1))[:, 0]


# ---------------------------------------------------------------- PointNet++
def _mlp2d(dims):
    layers = []
    for i, o in zip(dims[:-1], dims[1:]):
        layers += [nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU()]
    return nn.Sequential(*layers)


def _mlp1d(dims):
    layers = []
    for i, o in zip(dims[:-1], dims[1:]):
        layers += [nn.Conv1d(i, o, 1, bias=False), nn.BatchNorm1d(o), nn.ReLU()]
    return nn.Sequential(*layers)


def _gather(x, idx):
    b = torch.arange(x.shape[0], device=x.device).view(-1, *([1] * (idx.dim() - 1)))
    return x[b, idx]


class SetAbstraction(nn.Module):
    def __init__(self, npoint, radius, nsample, cin, mlp):
        super().__init__()
        self.npoint, self.radius, self.nsample = npoint, radius, nsample
        self.mlp = _mlp2d([cin + 3] + mlp)

    def forward(self, xyz, feat):                       # xyz (B,N,3), feat (B,N,C)
        from pytorch3d.ops import ball_query, sample_farthest_points
        new_xyz, _ = sample_farthest_points(xyz, K=self.npoint)
        _, idx, _ = ball_query(new_xyz, xyz, K=self.nsample, radius=self.radius, return_nn=False)
        first = idx[..., :1].expand_as(idx)              # pad short groups with their first neighbour
        idx = torch.where(idx < 0, first, idx).clamp_min(0)
        g_xyz = _gather(xyz, idx) - new_xyz[:, :, None]
        g = torch.cat([g_xyz, _gather(feat, idx)], -1) if feat is not None else g_xyz
        g = self.mlp(g.permute(0, 3, 1, 2))
        return new_xyz, g.max(-1).values.transpose(1, 2)


class FeaturePropagation(nn.Module):
    def __init__(self, cin, mlp):
        super().__init__()
        self.mlp = _mlp1d([cin] + mlp)

    def forward(self, xyz1, xyz2, feat1, feat2):        # interpolate feat2 from xyz2 to xyz1
        from pytorch3d.ops import knn_points
        d, idx, _ = knn_points(xyz1, xyz2, K=3)
        w = 1.0 / d.clamp_min(1e-10)
        w = w / w.sum(-1, keepdim=True)
        interp = (_gather(feat2, idx) * w[..., None]).sum(2)
        x = torch.cat([feat1, interp], -1) if feat1 is not None else interp
        return self.mlp(x.transpose(1, 2)).transpose(1, 2)


class PointNet2Seg(nn.Module):
    """PointNet++ (Qi et al., 2017) segmentation network with single-scale grouping.
    The radii of the ScanNet configuration are halved for coordinates in about [-0.45, 0.45]."""

    def __init__(self, cin=6):
        super().__init__()
        cf = cin - 3
        self.sa1 = SetAbstraction(1024, 0.05, 32, cf, [32, 32, 64])
        self.sa2 = SetAbstraction(256, 0.1, 32, 64, [64, 64, 128])
        self.sa3 = SetAbstraction(64, 0.2, 32, 128, [128, 128, 256])
        self.sa4 = SetAbstraction(16, 0.4, 32, 256, [256, 256, 512])
        self.fp4 = FeaturePropagation(256 + 512, [256, 256])
        self.fp3 = FeaturePropagation(128 + 256, [256, 256])
        self.fp2 = FeaturePropagation(64 + 256, [256, 128])
        self.fp1 = FeaturePropagation(cf + 128, [128, 128, 128])
        self.head = nn.Sequential(nn.Conv1d(128, 128, 1, bias=False), nn.BatchNorm1d(128), nn.ReLU(),
                                  nn.Dropout(0.5), nn.Conv1d(128, 1, 1))

    def forward(self, x):                                 # x: (B,C,N), first three channels are xyz
        x = x.transpose(1, 2).contiguous()
        xyz0, f0 = x[..., :3].contiguous(), x[..., 3:].contiguous()
        xyz1, f1 = self.sa1(xyz0, f0)
        xyz2, f2 = self.sa2(xyz1, f1)
        xyz3, f3 = self.sa3(xyz2, f2)
        xyz4, f4 = self.sa4(xyz3, f3)
        f3 = self.fp4(xyz3, xyz4, f3, f4)
        f2 = self.fp3(xyz2, xyz3, f2, f3)
        f1 = self.fp2(xyz1, xyz2, f1, f2)
        f0 = self.fp1(xyz0, xyz1, f0, f1)
        return self.head(f0.transpose(1, 2))[:, 0]


def build_model(arch: str, k: int = 20):
    if arch == "dgcnn":
        return DGCNNPartSeg(k=k)
    if arch == "pointnet2":
        return PointNet2Seg(cin=6)
    raise ValueError(arch)
