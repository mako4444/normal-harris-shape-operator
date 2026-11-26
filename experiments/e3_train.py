"""Experiment 3, training targets: per-point regression of the aggregate from a point cloud.

Targets: log(rho + eps) standardized within each shape; invisible points are left out of the loss.
    full      the aggregate over all 256 views
    fixed     one draw of L views per shape for the whole training
    resample  a new draw of L views per shape in every epoch
Test metrics on the test models: rank correlation with the reference target, and repeatability of
64 keypoints under a random rotation about the vertical axis and coordinate noise.

    python -m experiments.e3_train --arch dgcnn --mode resample --L 4 --seed 0
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from nhso.io import out_dir, write_csv
from nhso.networks import build_model


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/e3_targets")
    ap.add_argument("--out_root", default="outputs/e3_train")
    ap.add_argument("--arch", choices=["dgcnn", "pointnet2"], required=True)
    ap.add_argument("--mode", choices=["full", "fixed", "resample"], required=True)
    ap.add_argument("--L", type=int, default=0, help="views per target (ignored for full)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--eps_rel", type=float, default=1e-3, help="eps = eps_rel x median within the shape")
    ap.add_argument("--n_kp", type=int, default=64)
    ap.add_argument("--kp_radius", type=float, default=0.03)
    ap.add_argument("--device", default="cuda:0")
    return ap.parse_args()


def load_split(data: Path, split: str):
    out = []
    for r in csv.DictReader(open(data / "index.csv")):
        if r["split"] != split:
            continue
        z = np.load(data / r["file"])
        out.append({"xyz": z["xyz"], "normal": z["normal"], "pv": z["per_view"].astype(np.float32)})
    return out


def make_target(pv: np.ndarray, cols: np.ndarray | None, eps_rel: float):
    """pv: (V,P); cols=None uses all views. Returns (standardized log target, valid mask)."""
    x = pv if cols is None else pv[cols]
    with np.errstate(invalid="ignore"):
        rho = np.nanmean(x, 0)
    ok = np.isfinite(rho) & (rho > 0)
    t = np.zeros_like(rho)
    if ok.sum() > 10:
        eps = eps_rel * np.median(rho[ok])
        lg = np.log(rho[ok] + eps)
        t[ok] = (lg - lg.mean()) / (lg.std() + 1e-8)
    return t.astype(np.float32), ok


def rot_y(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float32)


def nms_keypoints(xyz, score, n, r):
    order = np.argsort(-score)
    keep = []
    for i in order:
        if all(np.linalg.norm(xyz[i] - xyz[j]) > r for j in keep):
            keep.append(i)
            if len(keep) == n:
                break
    return np.asarray(keep)


@torch.no_grad()
def predict(model, xyz, nrm, dev):
    x = torch.as_tensor(np.concatenate([xyz, nrm], 1).T[None], device=dev)
    return model(x)[0].cpu().numpy()


@torch.no_grad()
def evaluate(model, test, args, dev):
    model.eval()
    rng = np.random.default_rng(123)
    sp, rep = [], []
    for s in test:
        t_ref, ok = make_target(s["pv"], None, args.eps_rel)
        p = predict(model, s["xyz"], s["normal"], dev)
        sp.append(spearmanr(p[ok], t_ref[ok])[0])
        # repeatability: keypoints of the rotated, noisy copy are mapped back by point index
        R = rot_y(rng.uniform(0, 2 * np.pi))
        xyz2 = s["xyz"] @ R.T + rng.normal(scale=0.005, size=s["xyz"].shape).astype(np.float32)
        p2 = predict(model, xyz2, s["normal"] @ R.T, dev)
        k1 = nms_keypoints(s["xyz"], p, args.n_kp, args.kp_radius)
        k2 = nms_keypoints(s["xyz"], p2, args.n_kp, args.kp_radius)
        d = np.linalg.norm(s["xyz"][k1][:, None] - s["xyz"][k2][None], axis=-1)
        rep.append(float((d.min(1) < args.kp_radius).mean()))
    model.train()
    return float(np.nanmean(sp)), float(np.mean(rep))


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device(args.device)
    data = Path(args.data)
    train, test = load_split(data, "train"), load_split(data, "test")
    tag = (f"{args.mode}{args.L}" if args.mode != "full" else "full") + f"_s{args.seed}"
    out = out_dir(str(Path(args.out_root) / args.arch / tag), args)
    V = train[0]["pv"].shape[0]
    rng = np.random.default_rng(args.seed)
    fixed_cols = [rng.choice(V, args.L, replace=False) for _ in train] if args.mode == "fixed" else None

    model = build_model(args.arch, args.k).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    log = []
    t0 = time.time()
    for ep in range(args.epochs):
        perm = rng.permutation(len(train))
        tot = 0.0
        for b0 in range(0, len(perm), args.batch):
            xs, ts, ms = [], [], []
            for i in perm[b0:b0 + args.batch]:
                s = train[i]
                cols = None if args.mode == "full" else (
                    fixed_cols[i] if args.mode == "fixed" else rng.choice(V, args.L, replace=False))
                t, ok = make_target(s["pv"], cols, args.eps_rel)
                R = rot_y(rng.uniform(0, 2 * np.pi))                      # augmentation about the vertical axis
                xs.append(np.concatenate([s["xyz"] @ R.T, s["normal"] @ R.T], 1).T)
                ts.append(t)
                ms.append(ok)
            x = torch.as_tensor(np.stack(xs), device=dev)
            t = torch.as_tensor(np.stack(ts), device=dev)
            m = torch.as_tensor(np.stack(ms), device=dev).float()
            loss = ((model(x) - t) ** 2 * m).sum() / m.sum().clamp_min(1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
        sched.step()
        log.append({"epoch": ep + 1, "loss": tot, "sec": round(time.time() - t0, 1)})
        if (ep + 1) % 10 == 0:
            print(json.dumps(log[-1]), flush=True)
    spv, repv = evaluate(model, test, args, dev)
    res = {"arch": args.arch, "mode": args.mode, "L": args.L, "seed": args.seed,
           "test_spearman": spv, "test_repeatability": repv}
    (out / "result.json").write_text(json.dumps(res, indent=2))
    write_csv(out / "log.csv", log)
    torch.save(model.state_dict(), out / "model.pt")
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
