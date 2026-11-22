#!/usr/bin/env python3
"""Inverse-dynamics probe: can a small CNN infer the action from a frame pair?

High per-key accuracy means the action's effect is visible in the data (good
for a controllable world model). Chance = majority-class rate per key.
"""

import argparse
import glob
import json

import numpy as np
import torch
import torch.nn as nn
from pathlib import Path

ROOT = Path("data/supertux_l1_48")


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(6, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 4)),
            nn.Flatten(),
            nn.Linear(64 * 12, 128), nn.ReLU(),
            nn.Linear(128, 6),
        )

    def forward(self, a, b):
        return self.net(torch.cat([a, b], dim=1))


def sample_pairs(split, per_shard, max_total, gap=1):
    xs, ys = [], []
    files = sorted(glob.glob(str(ROOT / "shards" / split / "*.npy")))
    for f in files:
        try:
            frames = np.load(f, mmap_mode="r")
            acts = np.load(f.replace("/shards/", "/actions/"))
            valid = np.load(f.replace("/shards/", "/valid/"))
        except Exception:
            continue
        n = len(frames)
        cand = [i for i in range(n - gap) if valid[i] and valid[i + gap]]
        if len(cand) < 2:
            continue
        take = np.random.choice(cand, size=min(per_shard, len(cand)), replace=False)
        for i in take:
            xs.append((np.asarray(frames[i]), np.asarray(frames[i + gap])))
            ys.append(int(acts[i]))
        if len(xs) >= max_total:
            break
    X = np.stack(xs).astype(np.float32) / 127.5 - 1.0  # (N,2,H,W,3)
    X = X.transpose(0, 1, 4, 2, 3)  # (N,2,3,H,W)
    Y = np.zeros((len(ys), 6), dtype=np.float32)
    for i, m in enumerate(ys):
        for b in range(6):
            Y[i, b] = (m >> b) & 1
    return torch.from_numpy(X), torch.from_numpy(Y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gap", type=int, default=1)
    ap.add_argument("--per-shard", type=int, default=120)
    ap.add_argument("--max", type=int, default=60000)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--out", default="reports/inverse_probe.md")
    args = ap.parse_args()
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    Xtr, Ytr = sample_pairs("train", args.per_shard, args.max, args.gap)
    Xte, Yte = sample_pairs("test", args.per_shard, args.max // 3, args.gap)
    print(f"train pairs {len(Xtr)}, test pairs {len(Xte)}")
    model = Net().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    lossf = nn.BCEWithLogitsLoss()
    n = len(Xtr)
    bs = 256
    for ep in range(args.epochs):
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            a = Xtr[idx, 0].to(dev); b = Xtr[idx, 1].to(dev); y = Ytr[idx].to(dev)
            opt.zero_grad()
            loss = lossf(model(a, b), y)
            loss.backward(); opt.step()
            total += loss.item() * len(idx)
        print(f"epoch {ep+1} loss {total/n:.4f}")

    bits = ["LEFT", "RIGHT", "JUMP", "ACTION", "DOWN", "UP"]
    with torch.no_grad():
        def acc(X, Y):
            preds = []
            for i in range(0, len(X), 512):
                out = torch.sigmoid(model(X[i:i+512, 0].to(dev), X[i:i+512, 1].to(dev))).cpu()
                preds.append(out)
            pred = torch.cat(preds) > 0.5
            return (pred.float() == Y).float().mean(0).tolist()

        tr = acc(Xtr, Ytr)
        te = acc(Xte, Yte) if len(Xte) else [0.0] * 6
        chance = torch.maximum(Yte.mean(0), 1 - Yte.mean(0)).tolist() if len(Xte) else [0.5] * 6

    lines = ["# Inverse-dynamics probe", "", f"pairs: train {len(Xtr)}, test {len(Xte)} (gap={args.gap} frames)", "",
             "| key | train acc | test acc | majority baseline |", "|---|---|---|---|"]
    for i, b in enumerate(bits):
        lines.append(f"| {b} | {tr[i]:.3f} | {te[i]:.3f} | {chance[i]:.3f} |")
    lines.append(f"\nmean test acc: {sum(te)/6:.3f}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
