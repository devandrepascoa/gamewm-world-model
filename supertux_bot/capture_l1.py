#!/usr/bin/env python3
"""Generate diverse Welcome-to-Antarctica runs: expert + exploration mixes.

Produces runs_l1/run_XXX/{video.mp4, actions.csv, bot.log} which can be fed to
build_dataset.py. Exploration bursts cover LEFT/DOWN/UP/ACTION so a later
action-conditioned model has data for every key.
"""

import argparse
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEVEL = "data/levels/world1/welcome_antarctica.stl"


def make_jobs(n_expert, n_med, n_high, goals, per_goal):
    if goals:
        jobs = []
        seed = 5000
        for goal in goals:
            for _ in range(per_goal):
                jobs.append((0.05, seed, goal))
                seed += 1
        return jobs
    jobs = []
    for i in range(n_expert):
        jobs.append((0.0, 1000 + i, "none"))
    for i in range(n_med):
        jobs.append((0.15, 2000 + i, "none"))
    for i in range(n_high):
        jobs.append((0.40, 3000 + i, "none"))
    return jobs


def run_one(idx, explore, seed, goal, duration, turbo, outdir):
    out = outdir / f"run_{idx:03d}"
    cmd = [
        sys.executable, str(ROOT / "supertux_bot" / "session.py"),
        "--level", LEVEL,
        "--offscreen", "--turbo-hz", str(turbo),
        "--duration", str(duration),
        "--explore", str(explore),
        "--seed", str(seed),
        "--goal", goal,
        "--capture", str(out / "video.mp4"),
        "--logdir", str(out),
    ]
    try:
        subprocess.run(cmd, timeout=duration + 60, check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        pass
    return idx, explore, seed, goal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expert", type=int, default=40)
    ap.add_argument("--medium", type=int, default=50)
    ap.add_argument("--high", type=int, default=30)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--duration", type=float, default=8.0)
    ap.add_argument("--turbo-hz", type=int, default=720)
    ap.add_argument("--goals", default="", help="comma list: coins,blocks,enemies,powerups,mixed")
    ap.add_argument("--per-goal", type=int, default=25)
    ap.add_argument("--out", default="runs_l1")
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()

    out = ROOT / args.out
    if args.clean and out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    goals = [g.strip() for g in args.goals.split(",") if g.strip()]
    jobs = make_jobs(args.expert, args.medium, args.high, goals, args.per_goal)
    print(f"{len(jobs)} runs, {args.workers} workers -> {out}", flush=True)
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, i, e, s, g, args.duration, args.turbo_hz, out)
                for i, (e, s, g) in enumerate(jobs)]
        for fut in futs:
            fut.result()
            done += 1
            if done % 10 == 0:
                print(f"{done}/{len(jobs)}", flush=True)
    print("done")


if __name__ == "__main__":
    main()
