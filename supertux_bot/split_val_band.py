#!/usr/bin/env python3
"""Carve a validation band out of the training region.

Bands (world x):
  val  : [1600, 2400)  -> valid/val/<run>.npy   (same runs as train shards)
  test : [4200, 6000)  -> already in valid/test

train valid = original-valid & not val-band & not test-band
val valid   = original-valid & val-band

Recomputed from the aligned states/actions arrays in the dataset itself.
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path("data/supertux_l1_48")
VAL_BAND = (1600, 2400)
TEST_BAND = (4200, 6000)


def in_band(x, band):
    return (x >= band[0]) & (x < band[1])


def recompute(states, actions):
    T = len(states)
    xs, ys = states[:, 0], states[:, 1]
    valid = np.ones(T, dtype=bool)
    for i in range(1, T):
        if xs[i] == xs[i] and xs[i - 1] == xs[i - 1] and xs[i] < xs[i - 1] - 200:
            valid[max(0, i - 12): min(T, i + 3)] = False
    valid &= ~np.isnan(xs)
    for i in range(0, T - 6, 3):
        if valid[i] and abs(xs[i + 6] - xs[i]) < 0.5 and abs(ys[i + 6] - ys[i]) < 0.5:
            valid[i] = False
    return valid


def main():
    man = json.loads((ROOT / "manifest.json").read_text())
    (ROOT / "valid" / "val").mkdir(parents=True, exist_ok=True)
    n_train = n_val = 0
    for lvl in man["levels"]:
        if lvl.get("skipped") or lvl["split"] != "train":
            continue
        name = lvl["name"]
        st_p = ROOT / "states" / "train" / f"{name}.npy"
        ac_p = ROOT / "actions" / "train" / f"{name}.npy"
        if not st_p.exists():
            continue
        states = np.load(st_p)
        actions = np.load(ac_p)
        if len(actions) != len(states):
            continue
        base = recompute(states, actions)
        xs = states[:, 0]
        val_mask = in_band(xs, VAL_BAND)
        test_mask = in_band(xs, TEST_BAND)
        train_valid = base & ~val_mask & ~test_mask
        val_valid = base & val_mask
        np.save(ROOT / "valid" / "train" / f"{name}.npy", train_valid)
        np.save(ROOT / "valid" / "val" / f"{name}.npy", val_valid)
        lvl["valid_fraction"] = round(float(train_valid.mean()), 3)
        n_train += int(train_valid.sum())
        n_val += int(val_valid.sum())
    (ROOT / "manifest.json").write_text(json.dumps(man, indent=1))
    print(f"train valid frames {n_train:,} | val valid frames {n_val:,}")


if __name__ == "__main__":
    main()
