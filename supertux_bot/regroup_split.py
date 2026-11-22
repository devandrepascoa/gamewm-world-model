#!/usr/bin/env python3
"""Reassign train/test by spatial group (spawn x region), not random run hash.

Test = runs spawned in [4200, 6000); train = everything else. This makes the
test set measure dynamics in a held-out part of the level instead of
memorized frames. Moves existing shard files; no re-decoding.
"""

import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path("data/supertux_l1_48")
TEST_LO, TEST_HI = 4200, 6000


def spawn_x(state_path, valid_path):
    try:
        s = np.load(state_path)
        v = np.load(valid_path)
        for i in range(len(s)):
            if v[i] and np.isfinite(s[i, 0]):
                return float(s[i, 0])
    except Exception:
        pass
    return None


def main():
    man = json.loads((ROOT / "manifest.json").read_text())
    moved = 0
    test_n = 0
    for lvl in man["levels"]:
        if lvl.get("skipped"):
            continue
        name, split = lvl["name"], lvl["split"]
        st = ROOT / "states" / split / f"{name}.npy"
        va = ROOT / "valid" / split / f"{name}.npy"
        x = spawn_x(st, va)
        lvl["spawn_x"] = x
        new_split = "test" if (x is not None and TEST_LO <= x < TEST_HI) else "train"
        if new_split == "test":
            test_n += 1
        if new_split != split:
            for sub in ("shards", "actions", "states", "valid"):
                src = ROOT / sub / split / f"{name}.npy"
                dst = ROOT / sub / new_split / f"{name}.npy"
                if src.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(src), str(dst))
            lvl["split"] = new_split
            moved += 1
    (ROOT / "manifest.json").write_text(json.dumps(man, indent=1))
    print(f"moved {moved} runs; test runs now {test_n}/{len(man['levels'])}")


if __name__ == "__main__":
    main()
