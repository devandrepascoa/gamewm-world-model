#!/usr/bin/env python3
"""Replay the ORIGINAL run scripts (per-tick masks from actions.csv) and re-capture natively at
96x64 / 16 Hz (engine-synchronous every 4th tick). Same runs, same splits, same gameplay inputs.

Output mirrors data/supertux_l1_48 layout: shards/actions/states/valid per split + manifest.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

GAMEWM = Path(os.environ.get("GAMEWM_ROOT", Path(__file__).resolve().parents[1]))
DATA48 = GAMEWM / "data" / "supertux_l1_48"


def find_run_dir(name, roots):
    # run name is <topdir>_<child>; resolve by trying each top dir
    for root in roots:
        top = root.name
        if name.startswith(top + "_"):
            child = name[len(top) + 1:]
            d = root / child
            if (d / "actions.csv").is_file():
                return d
    # fallback: direct basename match anywhere
    for root in roots:
        for d in root.glob("*"):
            if d.name == name and (d / "actions.csv").is_file():
                return d
    return None


def load_mask_cmd(path):
    """tick -> mask from the original telemetry; returns dict and max tick."""
    ticks, masks = [], []
    for ln in path.read_text().splitlines()[1:]:
        p = ln.split(",")
        if len(p) < 3:
            continue
        try:
            ticks.append(int(p[0])); masks.append(int(p[1]))
        except ValueError:
            continue
    return dict(zip(ticks, masks)), (max(ticks) if ticks else 0)


def run_replay(work, cmd, max_tick, turbo, fps, w, h, timeout):
    d = Path(work); d.mkdir(parents=True, exist_ok=True)
    with open(d / "script.txt", "w") as f:
        for t in sorted(cmd):
            f.write(f"{t} {cmd[t]}\n")
    env = dict(os.environ)
    env["SUPERTUX_CAPTURE_EVERY"] = "4"
    env["SUPERTUX_CAPTURE_TICKS"] = str(d / "capture_ticks.txt")
    duration = max_tick / float(turbo) + 1.2
    logs = open(d / "session.out", "w")
    cmdline = [sys.executable, str(GAMEWM / "supertux_bot" / "session.py"),
               "--level", "data/levels/world1/welcome_antarctica.stl", "--offscreen",
               "--turbo-hz", str(turbo), "--fps", str(fps), "--width", str(w), "--height", str(h),
               "--duration", f"{duration:.3f}", "--script-file", str(d / "script.txt"),
               "--capture", str(d / "video.mp4"), "--logdir", str(d / "log")]
    r = subprocess.run(cmdline, env=env, timeout=timeout, stdout=logs, stderr=logs)
    logs.close()
    return r.returncode


def frames_from_video(path):
    cap = cv2.VideoCapture(str(path)); out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.asarray(out, np.uint8)


def convert(d, cmd, split, name):
    ticks = [int(x) for x in (d / "capture_ticks.txt").read_text().split()]
    frames = frames_from_video(d / "video.mp4")
    n = min(len(ticks), len(frames))
    ticks, frames = np.asarray(ticks[:n]), frames[:n]
    # keep frames whose 4-tick interval is fully inside the recorded command timeline
    tmax = max(cmd)
    keep = (ticks >= min(cmd)) & (ticks + 4 <= tmax)
    frames, ticks = frames[keep], ticks[keep]
    actions, mixed = [], 0
    for t in ticks:
        vals = [cmd.get(x, cmd[max(k for k in cmd if k <= x)]) for x in range(int(t), int(t) + 4)]
        vals = [v for v in vals if v is not None]
        actions.append(int(vals[0]) if vals else 0)
        if len(cmd) and len({cmd.get(x, vals[0]) for x in range(int(t), int(t) + 4)}) > 1:
            mixed += 1
    actions = np.asarray(actions, np.uint8)
    # validity: map replay tick to original 20fps frame idx ~ READY+3i and take original valid mask if any
    states = np.zeros((len(frames), 5), np.float32)
    rows = {}
    ac = d / "log" / "actions.csv"
    if ac.exists():
        for ln in ac.read_text().splitlines()[1:]:
            p = ln.split(",")
            if len(p) >= 7:
                try:
                    rows[int(p[0])] = [float(p[2]), float(p[3]), float(p[4]), float(p[5]), float(p[6])]
                except ValueError:
                    continue
    for k, t in enumerate(ticks):
        states[k] = rows.get(int(t), [0, 0, 0, 1, 1])
    valid = np.ones(len(frames), bool)
    return frames, actions, states, valid, mixed, int(ticks[0]) if len(ticks) else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/supertux_l1_96_16")
    ap.add_argument("--turbo", type=int, default=512)
    ap.add_argument("--fps", type=int, default=64)
    ap.add_argument("--width", type=int, default=96)
    ap.add_argument("--height", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=180)
    args = ap.parse_args()
    roots = sorted([p for p in GAMEWM.glob("runs_*") if p.is_dir()])
    out = GAMEWM / args.out
    raw = out / "raw"
    man48 = json.loads((DATA48 / "manifest.json").read_text())
    entries = man48["levels"]
    meta = {"source": str(DATA48), "settings": vars(args), "runs": [], "skipped": []}
    counts = {"train": 0, "val": 0, "test": 0}
    done = 0
    for e in entries:
        if args.limit and done >= args.limit:
            break
        name, split = e["name"], e["split"]
        src = find_run_dir(name, roots)
        if src is None:
            meta["skipped"].append({"name": name, "reason": "missing actions.csv"})
            continue
        cmd, tmax = load_mask_cmd(src / "actions.csv")
        if tmax < 64:
            meta["skipped"].append({"name": name, "reason": "too short"})
            continue
        d = raw / split / name
        rc = run_replay(d, cmd, tmax, args.turbo, args.fps, args.width, args.height, args.timeout)
        if rc != 0 or not (d / "capture_ticks.txt").is_file():
            meta["skipped"].append({"name": name, "reason": f"replay failed rc={rc}"})
            continue
        frames, acts, states, valid, mixed, t0 = convert(d, cmd, split, name)
        sp = out / "shards" / split / f"{name}.npy"
        apath = out / "actions" / split / f"{name}.npy"
        stpath = out / "states" / split / f"{name}.npy"
        vpath = out / "valid" / split / f"{name}.npy"
        for p in (sp, apath, stpath, vpath):
            p.parent.mkdir(parents=True, exist_ok=True)
        np.save(sp, frames); np.save(apath, acts); np.save(stpath, states); np.save(vpath, valid)
        counts[split] += 1
        done += 1
        meta["runs"].append({"name": name, "split": split, "frames": int(len(frames)),
                             "mixed_intervals": int(mixed), "start_tick": int(t0),
                             "orig_frames": int(e.get("frames", 0)),
                             "orig_events": e.get("events", {}),
                             "orig_valid_fraction": e.get("valid_fraction", 1.0)})
        if done % 10 == 0 or done == 1:
            print(f"[{done}] {name} {split} frames={len(frames)} mixed={mixed}", flush=True)
    meta["counts"] = counts
    meta["total_frames"] = int(sum(r["frames"] for r in meta["runs"]))
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(meta, indent=1))
    print("done", counts, "frames", meta["total_frames"], "skipped", len(meta["skipped"]))


if __name__ == "__main__":
    main()
