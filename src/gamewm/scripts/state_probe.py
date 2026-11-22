"""Train a small state-regression probe on real frames.

Used as the controllability instrument: applied to generated rollouts it
measures whether actions actually move/jump the world.

    python -m gamewm.scripts.state_probe --out data/ckpt/state_probe.pt
"""

import argparse
import glob
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from gamewm.platform import describe, get_device, require_accelerator


class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 4)), nn.Flatten(),
            nn.Linear(64 * 12, 128), nn.ReLU(), nn.Linear(128, 6),
        )

    def forward(self, x):
        return self.net(x)


# normalization: x/1e4, y/1e3, vx/320, vy/800, on_ground, bonus/6
NORM = torch.tensor([1e4, 1e3, 320.0, 800.0, 1.0, 6.0])


def gather(root, split, n):
    xs, ys = [], []
    files = sorted(glob.glob(str(Path(root) / "shards" / split / "*.npy")))
    rng = np.random.default_rng(0)
    per = max(1, n // max(1, len(files)))
    for f in files:
        try:
            frames = np.load(f, mmap_mode="r")
            states = np.load(f.replace("/shards/", "/states/"))
            valid = np.load(f.replace("/shards/", "/valid/")).astype(bool)
        except FileNotFoundError:
            continue
        idx = np.where(valid)[0]
        if len(idx) == 0:
            continue
        pick = rng.choice(idx, size=min(per, len(idx)), replace=False)
        for i in pick:
            fr = np.asarray(frames[i])
            xs.append(cv2.resize(fr, (48, 36), interpolation=cv2.INTER_AREA))
            s = states[i]
            ys.append([s[0], s[1], s[2], s[3], s[4], 0.0])
    X = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).float() / 127.5 - 1.0
    Y = torch.from_numpy(np.asarray(ys, dtype=np.float32)) / NORM
    return X, Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/supertux_l1_48")
    ap.add_argument("--out", default="data/ckpt/state_probe.pt")
    ap.add_argument("--samples", type=int, default=30000)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()
    dev = require_accelerator("state_probe")

    Xtr, Ytr = gather(args.root, "train", args.samples)
    Xva, Yva = gather(args.root, "train", 6000)  # same frames family; fine for probe
    print("train", Xtr.shape, "val", Xva.shape)

    model = Probe().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    dl = DataLoader(TensorDataset(Xtr, Ytr), batch_size=args.batch, shuffle=True)
    for ep in range(args.epochs):
        tot = 0.0
        for xb, yb in dl:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad()
            loss = F.mse_loss(model(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb)
        print(f"epoch {ep+1} loss {tot/len(Xtr):.4f}")

    model.eval()
    with torch.no_grad():
        pred = model(Xva.to(dev)).cpu()
    names = ["x", "y", "vx", "vy", "ground", "bonus"]
    for i, n in enumerate(names):
        p, g = pred[:, i], Yva[:, i]
        ss_res = ((p - g) ** 2).sum()
        ss_tot = ((g - g.mean()) ** 2).sum()
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        mae = (p - g).abs().mean() * NORM[i]
        print(f"  {n:6s} R2 {r2:+.3f}  MAE {mae:.3f} (units/1)")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "norm": NORM, "cfg": {"res": [36, 48]}}, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
