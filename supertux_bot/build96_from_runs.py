#!/usr/bin/env python3
"""Build the native 96x64 / 16 Hz dataset from regenerated original runs (runs96/<group>/<run>).

Frame k spans engine ticks [ticks[k], ticks[k]+4) (capture log), so:
  frames[k]  = video frame k (96x64 RGB)
  actions[k] = 12-ID of the engine mask applied during that interval (constant-checked; mixed flagged)
  states[k]  = telemetry at ticks[k]
  valid[k]   = original run validity mapped through the tick timeline (fallback: True)
Splits and run names are taken from the original manifest.
"""
import argparse
import csv
import json
import os
from pathlib import Path

import cv2
import numpy as np

G = Path(os.environ.get("GAMEWM_ROOT", Path(__file__).resolve().parents[1]))
DATA48 = G / "data" / "supertux_l1_48"


def map_id(mask):
    m = int(mask)
    left = (m & 1) != 0
    right = (m & 2) != 0
    h = 1 if left and not right else (2 if right and not left else 0)
    jump = 1 if (m & 4) else 0
    act = 1 if (m & 8) else 0
    return h * 4 + jump * 2 + act


def read_cmd(path):
    ticks, masks = [], []
    for ln in path.read_text().splitlines()[1:]:
        p = ln.split(",")
        if len(p) < 3:
            continue
        try:
            ticks.append(int(p[0])); masks.append(int(p[1]))
        except ValueError:
            continue
    return np.asarray(ticks), np.asarray(masks)


def frames_of(path):
    cap = cv2.VideoCapture(str(path)); out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.asarray(out, np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default="runs96")
    ap.add_argument("--out", default="data/supertux_l1_96_16")
    ap.add_argument("--min-frames", type=int, default=8)
    ap.add_argument("--require-aligned", action="store_true")
    args = ap.parse_args()
    runs_root = G / args.runs_root
    out = G / args.out
    man48 = json.loads((DATA48 / "manifest.json").read_text())
    split_by_name = {e["name"]: e["split"] for e in man48["levels"]}
    orig_valid = {}
    orig_val = {}
    for dirname in ("train", "test"):
        for p in sorted((DATA48 / "valid" / dirname).glob("*.npy")):
            orig_valid.setdefault(p.stem, np.load(p))
    for p in sorted((DATA48 / "valid" / "val").glob("*.npy")):
        orig_val[p.stem] = np.load(p)
    man96 = {"width": 96, "height": 64, "fps": 16, "capture_every_ticks": 4,
             "source": "regenerated original runs via supertux_bot/regen_from_originals.py",
             "levels": [], "skipped": []}
    stats = {"runs": 0, "frames": 0, "mixed": 0}
    for top in sorted(p for p in runs_root.iterdir() if p.is_dir()):
        for d in sorted(p for p in top.iterdir() if p.is_dir()):
            name = f"{top.name}_{d.name}"
            vid, ticklog = d / "video.mp4", d / "capture_ticks.txt"
            rawf = d / "frames.raw"
            cmd_csv = d / "actions.csv"
            if not ticklog.is_file() or not cmd_csv.is_file() or not (vid.is_file() or rawf.is_file()):
                man96["skipped"].append({"name": name, "reason": "missing files"})
                continue
            ticks = np.asarray([int(x) for x in ticklog.read_text().split()])
            if rawf.is_file():
                raw = np.fromfile(rawf, dtype=np.uint8)
                fsz = 64 * 96 * 3
                nf = len(raw) // fsz
                frames = raw[: nf * fsz].reshape(nf, 64, 96, 3)
            else:
                frames = frames_of(vid)
            if len(ticks) != len(frames):
                man96["skipped"].append({"name": name, "reason": f"unaligned ticks={len(ticks)} frames={len(frames)}"})
                continue
            n = min(len(ticks), len(frames))
            ticks, frames = ticks[:n], frames[:n]
            c_ticks, c_masks = read_cmd(cmd_csv)
            # mask lookup covering capture ticks (nearest previous command)
            mask_by_tick = dict(zip(c_ticks.tolist(), c_masks.tolist()))
            acts = np.zeros(n, np.uint8)
            mixed_flags = np.zeros(n, bool)
            mixed = 0
            for k, t in enumerate(ticks):
                raw = [mask_by_tick.get(t + j, None) for j in range(4)]
                incomplete = any(v is None for v in raw)   # fewer than 4 logged ticks
                vals = [v for v in raw if v is not None]
                if not vals:
                    prev = c_masks[c_ticks <= t]
                    v = prev[-1] if len(prev) else 0
                    vals = [v]
                acts[k] = map_id(vals[0])
                if incomplete or len(set(vals)) > 1:
                    mixed += 1
                    mixed_flags[k] = True
            states = np.zeros((n, 5), np.float32)
            row_at = {}
            for ln in cmd_csv.read_text().splitlines()[1:]:
                p = ln.split(",")
                if len(p) >= 7:
                    try:
                        row_at[int(p[0])] = [float(p[2]), float(p[3]), float(p[4]),
                                             float(p[5]), float(p[6])]
                    except ValueError:
                        continue
            for k, t in enumerate(ticks):
                states[k] = row_at.get(int(t), [0, 0, 0, 0, 1])
            def map_mask(arr):
                if arr is None or not len(arr):
                    return None          # fail closed: caller must reject the run
                t0 = int(c_ticks[0]) if len(c_ticks) else int(ticks[0])
                idx = np.clip((ticks - t0) // 3, 0, len(arr) - 1)
                return arr[idx].astype(bool)

            is_train = split_by_name.get(name) == "train"
            # NOTE: names are full level names ("runs_l1_run_000"); looking them up by the bare
            # directory name silently produced all-True masks (no validity, no val isolation).
            valid = map_mask(orig_valid.get(name))
            valid_val = map_mask(orig_val.get(name)) if is_train else None
            if valid is None or (is_train and valid_val is None):
                absent = [k for k, v in (("valid", valid), ("valid_val", valid_val)) if v is None]
                man96["skipped"].append({"name": name,
                                          "reason": "missing original " + "+".join(absent)})
                continue
            if not is_train:
                valid_val = np.zeros(n, bool)   # no val masks on test runs (never used)
            if n < args.min_frames:
                man96["skipped"].append({"name": name, "reason": f"short {n}"})
                continue
            split = split_by_name.get(name)
            if split is None:
                man96["skipped"].append({"name": name, "reason": "not in original manifest"})
                continue
            for sub, arr in (("shards", frames), ("actions", acts), ("states", states),
                             ("valid", valid), ("valid_val", valid_val), ("mixed", mixed_flags)):
                p = out / sub / split / f"{name}.npy"
                p.parent.mkdir(parents=True, exist_ok=True)
                np.save(p, arr)
            man96["levels"].append({"name": name, "split": split, "frames": int(n),
                                   "mixed_intervals": int(mixed), "source_dir": str(d.relative_to(G))})
            stats["runs"] += 1; stats["frames"] += n; stats["mixed"] += mixed
            if stats["runs"] % 50 == 0:
                print(f"built {stats['runs']} runs, {stats['frames']} frames", flush=True)
    man96["counts"] = {s: sum(1 for e in man96["levels"] if e["split"] == s) for s in ("train", "val", "test")}
    man96["stats"] = stats
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(man96, indent=1))
    print("done", stats, man96["counts"], "skipped", len(man96["skipped"]))


if __name__ == "__main__":
    main()
