#!/usr/bin/env python3
"""Convert captured sessions into training shards (parallel).

Input: runs/<run>/{video.mp4, actions.csv, bot.log}
Output: <out>/shards/<split>/<run>.npy        uint8 (T, H, W, 3)
        <out>/actions/<split>/<run>.npy       int64 (T,) action masks
        <out>/states/<split>/<run>.npy        float32 (T, 5) x,y,vx,vy,on_ground
        <out>/valid/<split>/<run>.npy         bool (T,) usable-frame mask
        <out>/manifest.json

Video is 20 fps and the game ticks at 60 Hz, so frame i maps to tick
READY_TICK + 3*i. Frames around deaths/respawns and in long stalls are marked
invalid (but kept, so action indices stay aligned).
"""

import argparse
import hashlib
import json
import re
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np


def read_ready_tick(path):
    try:
        for line in Path(path).read_text(errors="ignore").splitlines():
            m = re.match(r"READY (\d+)", line)
            if m:
                return int(m.group(1))
    except FileNotFoundError:
        pass
    return 0


def read_actions(path):
    rows = {}
    try:
        lines = Path(path).read_text(errors="ignore").splitlines()
    except FileNotFoundError:
        return rows
    for line in lines[1:]:
        p = line.split(",")
        if len(p) < 7:
            continue
        try:
            rows[int(p[0])] = (int(p[1]), float(p[2]), float(p[3]),
                               float(p[4]), float(p[5]), int(p[6]))
        except ValueError:
            continue
    return rows


def count_events(path):
    counts = {}
    try:
        for line in Path(path).read_text(errors="ignore").splitlines():
            if line.startswith("EVENT "):
                rest = line[6:].strip().split()
                kind = rest[0]
                if kind == "transform" and len(rest) > 2 and "->" in rest[2]:
                    kind = "transform_" + rest[2].replace("->", "_")
                counts[kind] = counts.get(kind, 0) + 1
    except FileNotFoundError:
        pass
    return counts


def load_video(path, width, height):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(frames) if frames else None


def process(job):
    name, split, rundir, out, width, height = job
    rundir, out = Path(rundir), Path(out)
    frames = load_video(rundir / "video.mp4", width, height)
    if frames is None or len(frames) < 24:
        return {"name": name, "split": split, "frames": 0, "skipped": True}

    # capture fires on g_frame % 3 == 0, first frame is the next multiple of 3
    # strictly after READY (verified with an engine-side tick sidecar)
    ready = read_ready_tick(rundir / "bot.log")
    tick0 = 3 * (ready // 3 + 1)
    actions = read_actions(rundir / "actions.csv")
    T = len(frames)
    masks = np.zeros(T, dtype=np.int64)
    states = np.full((T, 5), np.nan, dtype=np.float32)
    hit = 0
    for fi in range(T):
        row = actions.get(tick0 + fi * 3)
        if row is not None:
            masks[fi] = row[0]
            states[fi] = row[1:6]
            hit += 1

    # valid frames: not near a respawn, and actually moving
    valid = np.ones(T, dtype=bool)
    xs = states[:, 0]
    ys = states[:, 1]
    respawn_idx = [i for i in range(1, T) if xs[i] == xs[i] and xs[i - 1] == xs[i - 1]
                   and xs[i] < xs[i - 1] - 200]
    for j in respawn_idx:
        valid[max(0, j - 12):min(T, j + 3)] = False
    valid &= ~np.isnan(xs)
    for i in range(0, T - 6, 3):
        if valid[i] and abs(xs[i + 6] - xs[i]) < 0.5 and abs(ys[i + 6] - ys[i]) < 0.5:
            valid[i] = False

    target = out / "shards" / split
    target.mkdir(parents=True, exist_ok=True)
    np.save(target / f"{name}.npy", frames)
    for sub, arr in (("actions", masks), ("states", states), ("valid", valid)):
        d = out / sub / split
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / f"{name}.npy", arr)

    finished = "FINISHED win=1" in (rundir / "bot.log").read_text(errors="ignore")
    return {
        "name": name,
        "split": split,
        "frames": int(T),
        "action_coverage": round(hit / T, 3),
        "valid_fraction": round(float(valid.mean()), 3),
        "finished": finished,
        "events": count_events(rundir / "bot.log"),
        "skipped": False,
    }


def split_of(name, test_frac):
    h = int(hashlib.md5(name.encode()).hexdigest(), 16) % 1000
    return "test" if h < int(test_frac * 1000) else "train"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs", nargs="+")
    ap.add_argument("--out", default="data/supertux")
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--height", type=int, default=96)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    jobs = []
    seen = set()
    for runs in args.runs:
        root = Path(runs)
        if not root.exists():
            continue
        for d in sorted(root.iterdir()):
            if not (d / "video.mp4").exists():
                continue
            name = f"{root.name}_{d.name}"
            if name in seen:
                continue
            seen.add(name)
            jobs.append((name, split_of(name, args.test_frac), str(d),
                         args.out, args.width, args.height))

    if not jobs:
        raise SystemExit("no runs with video.mp4 found")

    manifest = {"width": args.width, "height": args.height, "fps": 20, "levels": []}
    print(f"{len(jobs)} runs, {args.workers} workers", flush=True)
    with Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(process, jobs), 1):
            manifest["levels"].append(res)
            if res.get("skipped"):
                print(f"[{i}/{len(jobs)}] skip {res['name']}", flush=True)
            else:
                print(f"[{i}/{len(jobs)}] {res['split']:5s} {res['frames']:5d} "
                      f"act={res['action_coverage']:.0%} valid={res['valid_fraction']:.0%} "
                      f"events={sum(res['events'].values()):4d} {res['name']}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    ok = [l for l in manifest["levels"] if not l.get("skipped")]
    fin = sum(1 for l in ok if l["finished"])
    ev = {}
    for l in ok:
        for k, v in l.get("events", {}).items():
            ev[k] = ev.get(k, 0) + v
    total = sum(l["frames"] for l in ok)
    pairs = sum(int(l["frames"] * l.get("valid_fraction", 0)) for l in ok)
    print(f"wrote {len(ok)} runs ({fin} finished), {total:,} frames "
          f"({pairs:,} valid) -> {out.resolve()}")
    if ev:
        print("events:", dict(sorted(ev.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    main()
