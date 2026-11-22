#!/usr/bin/env python3
"""Run the bot across many levels, capturing video + action logs.

    python supertux_bot/capture_all.py --workers 2 --duration 70

Skips editor-test levels and scripted cutscene files. Results go to runs/<stem>/
and a summary is written to runs/manifest.json.
"""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEVELS = ROOT / "vendor" / "supertux" / "data" / "levels"
SKIP_PARTS = {"test"}
SKIP_WORDS = ("cutscene", "intro")


def discover():
    found = []
    for p in sorted(LEVELS.rglob("*.stl")):
        rel = p.relative_to(LEVELS)
        if any(part in SKIP_PARTS for part in rel.parts):
            continue
        if any(w in p.stem for w in SKIP_WORDS):
            continue
        found.append(p)

    def priority(p):
        rel = p.relative_to(LEVELS).as_posix()
        if rel.startswith("world"):
            return (0, rel)
        if rel.startswith("bonus"):
            return (1, rel)
        return (2, rel)

    return sorted(found, key=priority)


def run_level(level, duration, offscreen, turbo_hz, idx):
    name = level.relative_to(LEVELS).with_suffix("").as_posix().replace("/", "__")
    rundir = ROOT / "runs" / name
    cmd = [
        sys.executable, str(ROOT / "supertux_bot" / "session.py"),
        "--level", str(level.relative_to(ROOT / "vendor" / "supertux")),
        "--duration", str(duration),
        "--capture", str(rundir / "video.mp4"),
        "--logdir", str(rundir),
    ]
    if offscreen:
        cmd += ["--offscreen", "--turbo-hz", str(turbo_hz)]
    try:
        subprocess.run(cmd, timeout=duration + 60, check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        pass
    finished = False
    max_x = 0
    try:
        log = (rundir / "bot.log").read_text(errors="ignore")
        finished = "FINISHED win=1" in log
        for line in log.splitlines():
            if line.startswith("f"):
                parts = line.split()
                if len(parts) > 2 and parts[1].startswith("x="):
                    max_x = max(max_x, int(float(parts[1][2:])))
        frames = (rundir / "actions.csv").read_text(errors="ignore").count("\n")
    except FileNotFoundError:
        frames = 0
    return {"level": level.relative_to(LEVELS).as_posix(), "name": name,
            "finished": finished, "max_x": max_x, "ticks": frames}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--duration", type=float, default=70.0)
    ap.add_argument("--only", default=None, help="substring filter on level path")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offscreen", action="store_true")
    ap.add_argument("--turbo-hz", type=int, default=720)
    args = ap.parse_args()

    levels = discover()
    if args.only:
        levels = [l for l in levels if args.only in str(l)]
    if args.limit:
        levels = levels[: args.limit]
    print(f"{len(levels)} levels, {args.workers} workers", flush=True)

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_level, l, args.duration, args.offscreen, args.turbo_hz, i)
                for i, l in enumerate(levels)]
        for i, fut in enumerate(futs):
            r = fut.result()
            results.append(r)
            print(f"[{i+1}/{len(levels)}] {r['level']:45s} "
                  f"finished={r['finished']} max_x={r['max_x']} ticks={r['ticks']}",
                  flush=True)

    (ROOT / "runs").mkdir(exist_ok=True)
    (ROOT / "runs" / "manifest.json").write_text(json.dumps(results, indent=1))
    ok = sum(1 for r in results if r["finished"])
    print(f"done: {ok}/{len(results)} finished")


if __name__ == "__main__":
    main()
