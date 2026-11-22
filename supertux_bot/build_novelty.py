#!/usr/bin/env python3
"""Per-frame novelty flags (8x8 dHash) for dedup-aware sampling.

novelty[i] = 1 if frame i's 64-bit dHash is not equal to any of the previous
32 frames in the same run (detects static/duplicate stretches). Writes
``data/supertux_l1_48/novelty/train/<run>.npy`` uint8 and reports how many
valid 20-frame windows would be affected by a dedup weight.
"""

import glob
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("data/supertux_l1_48")
W = 20
LOOKBACK = 32


def dhash(frame):
    g = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (g[:, :-1] > g[:, 1:]).astype(np.uint64)
    h = np.uint64(0)
    for v in bits.flatten():
        h = (h << np.uint64(1)) | v
    return h


def main():
    out_dir = ROOT / "novelty" / "train"
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(str(ROOT / "shards" / "train" / "*.npy")))
    total_affected = 0
    total_windows = 0
    for f in files:
        name = Path(f).stem
        arr = np.load(f, mmap_mode="r")
        T = len(arr)
        hashes = np.zeros(T, dtype=np.uint64)
        for i in range(T):
            hashes[i] = dhash(np.asarray(arr[i]))
        novel = np.ones(T, dtype=np.uint8)
        for i in range(T):
            lo = max(0, i - LOOKBACK)
            if i > lo and np.any(hashes[lo:i] == hashes[i]):
                novel[i] = 0
        np.save(out_dir / f"{name}.npy", novel)
        valid_p = ROOT / "valid" / "train" / f"{name}.npy"
        if valid_p.exists():
            v = np.load(valid_p).astype(bool)
            if len(v) >= W:
                c = np.convolve(v.astype(np.int32), np.ones(W, dtype=np.int32), "valid")
                starts = np.where(c == W)[0]
                if len(starts):
                    means = np.array(
                        [novel[s:s + W].mean() for s in starts], dtype=np.float32
                    )
                    total_affected += int((means < 0.5).sum())
                    total_windows += len(starts)
    frac = 100.0 * total_affected / max(1, total_windows)
    print(f"novelty arrays: {len(files)} runs")
    print(f"valid windows affected by dedup weight: {total_affected:,}/{total_windows:,} ({frac:.1f}%)")
    Path("reports").mkdir(exist_ok=True)
    Path("reports/novelty_calibration.md").write_text(
        f"# Novelty/dedup calibration\n\n"
        f"- dHash 8x8, lookback {LOOKBACK} frames\n"
        f"- valid {W}-frame windows: {total_windows:,}\n"
        f"- windows with mean novelty < 0.5: {total_affected:,} ({frac:.1f}%)\n"
    )


if __name__ == "__main__":
    main()
