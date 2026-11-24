"""Turn recorded coverage runs into a native96 dataset directory.

Each run directory (frames.npy + actions.csv + capture_ticks.txt with "<frame> <mask>") becomes one
level with shards/actions/states/valid arrays, so it can be merged into a training mix exactly like
the real corpus or the paired groups.

Action convention (measured, see _edm96fix/CF_VERDICT.md): the mask logged WITH frame k is the one
applied while frame k was produced, while the loader assumes slot j produced frame start+j, so the
stored action array is act[i] = mask[i+1].

    python supertux_bot/add_runs_to_dataset.py --runs runs_cov_v1 --out data/supertux_l1_96_cov_v1
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np


def mean_pan(frames, stride=25):
    """Mean horizontal scene shift between sampled consecutive frames, in px/frame.

    This is the only motion measure that is not confounded by scene texture: mean pixel difference
    reads a 1-2 px pan over low-texture snow as "static", which produced a false alarm on an earlier
    batch. Real play pans about 1.5 px/frame rightward and 0.8 leftward, so a near-zero pan means a
    capture that parked rather than followed.
    """
    n = len(frames)
    if n < 3:
        return 0.0
    out = []
    for i in range(0, n - 1, max(1, stride)):
        a = cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY).astype(np.float32)
        b = cv2.cvtColor(frames[i + 1], cv2.COLOR_RGB2GRAY).astype(np.float32)
        try:
            (dx, _dy), _resp = cv2.phaseCorrelate(a, b)
        except cv2.error:
            continue
        out.append(abs(float(dx)))
    return float(np.mean(out)) if out else 0.0


def mask_to_id(m: int) -> int:
    """Engine mask (LEFT 1, RIGHT 2, JUMP 4, ACT 8) -> 12-id action space."""
    m = int(m)
    d = 1 if (m & 1) else (2 if (m & 2) else 0)
    return d * 4 + (2 if (m & 4) else 0) + (1 if (m & 8) else 0)


def mirror_action(acts: np.ndarray) -> np.ndarray:
    """Swap LEFT and RIGHT, keeping the jump and action bits.

    The engine's camera pans right at ~20 px/frame but left at only ~0.8 px/frame (measured by phase
    correlation on real corpus segments), so no recording of play contains a leftward camera pan. A
    horizontally mirrored copy of a rightward run is statistically identical to one, so mirroring the
    data is the only way to give the model leftward panning without touching the engine.
    """
    out = acts.astype(np.int64).copy()
    d = out // 4
    rest = out % 4
    new_d = np.where(d == 1, 2, np.where(d == 2, 1, d))
    return new_d * 4 + rest


def mirror_run(frames, acts, states, valid):
    return (frames[:, :, ::-1].copy(), mirror_action(acts),
            np.stack([-states[:, 0], states[:, 1], -states[:, 2], states[:, 3], states[:, 4]], axis=1),
            valid)


def load_run(d: Path):
    fr = d / "frames.npy"
    tl = d / "capture_ticks.txt"
    ac = d / "actions.csv"
    if not (fr.is_file() and tl.is_file() and ac.is_file()):
        return None
    frames = np.load(fr)
    parts = [ln.split() for ln in tl.read_text().splitlines() if ln.strip()]
    if not parts or len(parts[0]) != 2:
        return None
    n = min(len(frames), len(parts))
    if n < 16:
        return None
    frames = frames[:n].astype(np.uint8)
    masks = np.asarray([int(p[1]) for p in parts[:n]], dtype=np.int64)
    shifted = np.concatenate([masks[1:], masks[-1:]])
    acts = np.asarray([mask_to_id(m) for m in shifted], dtype=np.int64)

    times = np.load(d / "frame_times.npy") if (d / "frame_times.npy").is_file() else None
    if times is not None:
        times = times[:n]
    else:
        times = np.arange(n, dtype=np.float64) / 16.0
    rows = []
    with open(ac) as fh:
        for r in csv.DictReader(fh):
            try:
                rows.append((float(r["x"]), float(r["y"]), float(r["vx"]), float(r["vy"]),
                             float(r["on_ground"]), float(r["t"])))
            except (KeyError, ValueError):
                continue
    rows = np.asarray(rows, dtype=np.float64) if rows else np.zeros((0, 6))
    if len(rows):
        st = np.stack([np.interp(times, rows[:, 5], rows[:, c]) for c in range(5)], axis=1)
    else:
        st = np.zeros((n, 5), dtype=np.float64)
    valid = np.ones(n, bool)
    bad = (st[:, 0] < -100.0) | (st[:, 1] > 2000.0)
    if bad.any():
        valid[int(np.argmax(bad)):] = False
    return frames, acts, st.astype(np.float32), valid


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--min-pan", type=float, default=0.0,
                    help="skip runs whose mean |camera pan| is below this (px/frame)")
    ap.add_argument("--mirror", action="store_true",
                    help="also emit a horizontally mirrored copy of every run (<name>_m)")
    args = ap.parse_args(argv)
    src = Path(args.runs).resolve()
    out = Path(args.out).resolve()
    if out.exists():
        raise SystemExit("%s exists; choose a fresh root" % out)
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    for sub in ("shards", "actions", "states", "valid"):
        for split in ("train", "test"):
            (tmp / sub / split).mkdir(parents=True, exist_ok=True)

    dirs = [d for d in sorted(src.iterdir()) if d.is_dir() and d.name != "scripts"]
    levels = {"train": [], "test": []}
    kept = 0
    pans = []
    for i, d in enumerate(dirs):
        got = load_run(d)
        if got is None:
            continue
        frames, acts, st, valid = got
        pan = mean_pan(frames)
        if args.min_pan > 0 and pan < args.min_pan:
            print("  skip %s: pan %.2f < %.2f px/frame" % (d.name, pan, args.min_pan))
            continue
        split = "test" if (i % max(1, int(round(1.0 / max(args.test_frac, 1e-6)))) == 0) else "train"
        name = d.name
        np.save(tmp / "shards" / split / (name + ".npy"), frames)
        np.save(tmp / "actions" / split / (name + ".npy"), acts)
        np.save(tmp / "states" / split / (name + ".npy"), st)
        np.save(tmp / "valid" / split / (name + ".npy"), valid)
        levels[split].append(name)
        kept += 1
        pans.append(pan)
        if args.mirror:
            mname = name + "_m"
            mf, ma, ms, mv = mirror_run(frames, acts, st, valid)
            np.save(tmp / "shards" / split / (mname + ".npy"), mf)
            np.save(tmp / "actions" / split / (mname + ".npy"), ma)
            np.save(tmp / "states" / split / (mname + ".npy"), ms)
            np.save(tmp / "valid" / split / (mname + ".npy"), mv)
            levels[split].append(mname)
    if not kept:
        shutil.rmtree(tmp, ignore_errors=True)
        raise SystemExit("no usable runs in %s" % src)
    man = {"width": 96, "height": 64, "fps": 16, "capture_every_ticks": 4,
           "source": "supertux_bot/add_runs_to_dataset.py (%s)" % src.name,
           "levels": [{"name": n, "split": "train"} for n in levels["train"]]
                     + [{"name": n, "split": "test"} for n in levels["test"]],
           "counts": {"train": len(levels["train"]), "test": len(levels["test"]),
                      "val": 0}}
    (tmp / "manifest.json").write_text(json.dumps(man, indent=1))
    tmp.rename(out)
    if pans:
        print("camera pan: mean %.2f  min %.2f  max %.2f px/frame (n=%d)"
              % (float(np.mean(pans)), float(np.min(pans)), float(np.max(pans)), len(pans)))
    print("coverage dataset: %d runs -> %s (train %d / test %d)"
          % (kept, out, len(levels["train"]), len(levels["test"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
