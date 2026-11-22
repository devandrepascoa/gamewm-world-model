"""Generate tiny synthetic shards to smoke-test the pipeline without the dataset.

    python -m gamewm.scripts.make_synthetic --out data/synth
"""

import argparse
from pathlib import Path

import numpy as np


def make_clip(n, size, seed):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    base = ((xx + yy) * 3 % 256).astype(np.int16)
    x = int(rng.integers(2, size - 8))
    y = int(rng.integers(2, size - 8))
    vx, vy = 2, 1
    out = []
    for t in range(n):
        f = np.stack([base, (base + t) % 256, (base - t) % 256], axis=-1).astype(np.int16)
        f[y : y + 6, x : x + 6] = 230
        f = np.clip(f + rng.normal(0, 3, f.shape), 0, 255).astype(np.uint8)
        out.append(f)
        x += vx
        y += vy
        if not (0 <= x <= size - 6):
            vx = -vx
            x += 2 * vx
        if not (0 <= y <= size - 6):
            vy = -vy
            y += 2 * vy
    return np.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synth")
    ap.add_argument("--size", type=int, default=32)
    ap.add_argument("--clips", type=int, default=20)
    ap.add_argument("--frames", type=int, default=240)
    args = ap.parse_args()

    root = Path(args.out) / f"shards{args.size}"
    n_train = int(args.clips * 0.8)
    for i in range(args.clips):
        split = "train" if i < n_train else "test"
        (root / split).mkdir(parents=True, exist_ok=True)
        np.save(root / split / f"clip{i:03d}.npy", make_clip(args.frames, args.size, seed=i))
    print(f"wrote {args.clips} synthetic clips to {root}")


if __name__ == "__main__":
    main()
