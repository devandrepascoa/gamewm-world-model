#!/usr/bin/env python3
"""Native 96x64 / 16 Hz / 12-action SuperTux capture using the in-engine 4-tick hook.

Each run: optional prefix replay (RIGHT) to a settled state, then a segment of actions each held
for exactly 4 logical ticks (64 Hz -> 16 Hz). Capture is synchronous to the engine (env
SUPERTUX_CAPTURE_EVERY=4, SUPERTUX_CAPTURE_TICKS log), so captured frame k spans ticks
[tk, tk+4) from the capture-tick log (no wall-clock guessing).

Runs mix (plan): 40% traversals, 40% shared-prefix branch experiments, 20% exploration.
Output: shards/actions/states/valid per run + manifest; split by run 80/10/10.
"""
import argparse
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(os.environ.get("GAMEWM_ROOT", Path(__file__).resolve().parents[1]))
MASK = {"none": 0, "left": 1, "right": 2}
JUMP, ACTION = 4, 8


def id_to_mask(aid):
    h = aid >> 2
    mask = {0: 0, 1: MASK["left"], 2: MASK["right"]}[h]
    if aid & 2:
        mask |= JUMP
    if aid & 1:
        mask |= ACTION
    return mask


def plan_run(kind, rng, prefix_ticks, segment_ticks):
    """Return (list of (tick, mask) script entries, list of per-frame action IDs)."""
    script = []
    # prefix: walk right with occasional small hops to reach varied states
    t = 0
    while t < prefix_ticks:
        t += 4
        script.append((t, MASK["right"] | (JUMP if (t // 4) % 17 == 0 else 0)))
    actions = []
    n_frames = segment_ticks // 4
    if kind == "traversal":
        i = 0
        while i < n_frames:
            block = rng.choice([4, 6, 10])
            aid = rng.choice([0, 4, 6, 9, 10, 11, 5, 7])  # right/left + jump/action combos
            for _ in range(min(block, n_frames - i)):
                actions.append(aid); i += 1
    elif kind == "branch":
        # one action held for the whole segment, branch differs per run
        aid = rng.choice(range(12))
        actions = [aid] * n_frames
    else:  # exploration
        i = 0
        while i < n_frames:
            block = rng.randint(2, 13)
            aid = rng.randint(0, 11)
            for _ in range(min(block, n_frames - i)):
                actions.append(aid); i += 1
    for j, aid in enumerate(actions):
        script.append((prefix_ticks + 4 * j + 1, id_to_mask(aid)))
    return script, actions


def write_script(path, script):
    with open(path, "w") as f:
        for t, m in script:
            f.write(f"{t} {m}\n")


def run_session(work, prefix_ticks, segment_ticks, turbo, fps, width, height, timeout):
    d = Path(work)
    d.mkdir(parents=True, exist_ok=True)
    ticks_log = d / "capture_ticks.txt"
    env = dict(os.environ)
    env["SUPERTUX_CAPTURE_EVERY"] = "4"
    env["SUPERTUX_CAPTURE_TICKS"] = str(ticks_log)
    total_ticks = prefix_ticks + segment_ticks
    duration = total_ticks / float(turbo) + 0.8
    cmd = [sys.executable, str(ROOT / "supertux_bot" / "session.py"),
           "--level", "data/levels/world1/welcome_antarctica.stl", "--offscreen",
           "--turbo-hz", str(turbo), "--fps", str(fps), "--width", str(width),
           "--height", str(height), "--duration", f"{duration:.3f}",
           "--script-file", str(d / "script.txt"), "--capture", str(d / "video.mp4"),
           "--logdir", str(d / "log")]
    subprocess.run(cmd, env=env, timeout=timeout, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return ticks_log


def frames_from_video(path):
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.asarray(out, np.uint8)


def convert(d, actions_all, prefix_ticks, turbo):
    ticks = [int(x) for x in Path(d, "capture_ticks.txt").read_text().split()]
    frames = frames_from_video(Path(d, "video.mp4"))
    n = min(len(ticks), len(frames))
    ticks, frames = ticks[:n], frames[:n]
    # frame k covers 4 ticks starting at ticks[k]; action id from the segment block owning that tick
    seg_start = prefix_ticks + 1
    acts = np.zeros(n, np.int64)
    for k in range(n):
        rel = ticks[k] - seg_start
        idx = rel // 4
        if idx < 0:
            idx = 0
        if idx >= len(actions_all):
            idx = len(actions_all) - 1
        acts[k] = actions_all[idx]
    # keep exactly the segment frames: ticks in [seg_start, seg_start+segment_ticks)
    seg_end = seg_start + int(round((len(actions_all)) * 4))
    keep = np.array([seg_start <= ticks[k] < seg_end for k in range(n)])
    frames, acts = frames[keep], acts[keep]
    n = len(frames)
    # telemetry per frame from actions.csv
    states = np.zeros((n, 5), np.float32)
    rows = {}
    ac = Path(d, "log", "actions.csv")
    if ac.exists():
        for ln in ac.read_text().splitlines()[1:]:
            p = ln.split(",")
            if len(p) >= 7:
                try:
                    rows[int(p[0])] = [float(p[2]), float(p[3]), float(p[4]),
                                       float(p[5]), float(p[6])]
                except ValueError:
                    continue
    for k in range(n):
        states[k] = rows.get(ticks[k], [0, 0, 0, 0, 1])
    valid = np.ones(n, bool)
    return frames, acts, states, valid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/supertux_l1_96_16")
    ap.add_argument("--runs", type=int, default=300)
    ap.add_argument("--prefix-ticks", type=int, default=256)
    ap.add_argument("--segment-ticks", type=int, default=512)
    ap.add_argument("--turbo", type=int, default=256)
    ap.add_argument("--fps", type=int, default=64)
    ap.add_argument("--width", type=int, default=96)
    ap.add_argument("--height", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=120)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    root = Path(args.out)
    raw = root / "raw"
    manifest = {"settings": vars(args), "action_ids":
                "h*4 + jump_held*2 + action_held (h: 0 none,1 left,2 right)",
                "action_holds_ticks": 4, "runs": []}
    n = args.runs
    n_tr = int(round(0.4 * n)); n_br = int(round(0.4 * n)); n_ex = n - n_tr - n_br
    kinds = ["traversal"] * n_tr + ["branch"] * n_br + ["exploration"] * n_ex
    rng.shuffle(kinds)
    splits = {"train": [], "val": [], "test": []}
    for i, kind in enumerate(kinds):
        name = f"runs_96_{kind}_{i:04d}"
        d = raw / name
        script, actions_all = plan_run(kind, rng, args.prefix_ticks, args.segment_ticks)
        write_script(d / "script.txt", script) if d.exists() else (d.mkdir(parents=True), write_script(d / "script.txt", script))
        run_session(d, args.prefix_ticks, args.segment_ticks, args.turbo, args.fps,
                    args.width, args.height, args.timeout)
        frames, acts, states, valid = convert(d, actions_all, args.prefix_ticks, args.turbo)
        split = "train" if i < int(0.8 * n) else ("val" if i < int(0.9 * n) else "test")
        splits[split].append(name)
        sp = root / "shards" / split / f"{name}.npy"
        apath = root / "actions" / split / f"{name}.npy"
        stpath = root / "states" / split / f"{name}.npy"
        vpath = root / "valid" / split / f"{name}.npy"
        for p in (sp, apath, stpath, vpath):
            p.parent.mkdir(parents=True, exist_ok=True)
        np.save(sp, frames); np.save(apath, acts.astype(np.uint8))
        np.save(stpath, states); np.save(vpath, valid)
        manifest["runs"].append({"name": name, "kind": kind, "split": split,
                                 "frames": int(len(frames)), "start_tick": int(args.prefix_ticks + 1)})
        print(f"[{i+1}/{n}] {name} {kind} frames={len(frames)}", flush=True)
    manifest["splits"] = {k: len(v) for k, v in splits.items()}
    manifest["total_frames"] = int(sum(r["frames"] for r in manifest["runs"]))
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
