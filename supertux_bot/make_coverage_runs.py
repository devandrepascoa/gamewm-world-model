"""Generate coverage runs: the WORLD, not a commuting bot.

A world model has to know what happens when you go left, when you reverse at speed, when you stand
still and then move. A bot playing the level does almost none of that: LEFT is 6x rarer than RIGHT
and a sharp reversal appears about once per 750 frames. This generator scripts exactly those
regimes and records them with the same stride-4 session runner as the paired branches.

Behaviours (wall-clock bot scripts; masks LEFT=1, RIGHT=2, JUMP=4):
  left_long    hold LEFT for the whole episode
  left_jump    hold LEFT + JUMP
  stand_left   NOOP for 1 s, then LEFT   (the fair left test the model currently fails)
  stand_right  NOOP for 1 s, then RIGHT  (matched control)
  oscillate    RIGHT 0.75 s / LEFT 0.75 s, repeated - many reversals
  reverse      RIGHT 1.5 s / LEFT 1.5 s, repeated - reversals from full speed

Each run starts from the same standing, flat, mid-level seed pool as the paired generator.

    python supertux_bot/make_coverage_runs.py --n 12 --seed-offset 500 --dry-run
"""
from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "supertux_bot"))

from make_paired_branches import seed_positions   # noqa: E402

MASK_LEFT, MASK_RIGHT, MASK_JUMP = 1, 2, 4


def _oscillate(left_ms, right_ms, cycles, jump=False):
    """Alternate RIGHT / LEFT, optionally holding JUMP throughout."""
    out, t = ["0 0"], 0.0
    base = {"r": MASK_RIGHT, "l": MASK_LEFT}
    for c in range(cycles):
        for key, dur in (("r", right_ms), ("l", left_ms)):
            m = base[key] | (MASK_JUMP if jump else 0)
            out.append("%.2fs %d" % (t, m))
            t += dur
    out.append("%.2fs 0" % t)
    return "\n".join(out) + "\n"


BEHAVIOURS = {
    # steady leftward motion: 6 % of the corpus had this before
    "left_long":  "0 %d\n" % MASK_LEFT,
    "left_jump":  "0 %d\n" % (MASK_LEFT | MASK_JUMP),
    # standing start, then move: the transition the model has never seen from a sprint context
    "stand_left": "0 0\n1.0s %d\n" % MASK_LEFT,
    "stand_right": "0 0\n1.0s %d\n" % MASK_RIGHT,
    # reversals at speed: ~1.3 per 1000 frames in normal play
    "oscillate":  _oscillate(0.75, 0.75, 4),
    "reverse":    _oscillate(1.5, 1.5, 2),
    "osc_jump":   _oscillate(0.75, 0.75, 4, jump=True),
}


def reap_orphan_engines():
    """Kill game engines left behind by a previous capture that was killed abruptly.

    session.py stops its engine in a ``finally`` block, but a SIGKILL to the session (an aborted run,
    a watchdog timeout) skips it and the engine is reparented to init, where it keeps consuming ~4 % of
    a core forever. Sixteen of them had accumulated by 2026-11-25 (up to a day old) and were competing
    with the trainer for CPU. Sweeping at start is cheap and makes the leak self-healing.
    """
    killed = 0
    for pid_dir in Path("/proc").iterdir():
        if not pid_dir.name.isdigit():
            continue
        try:
            cmd = (pid_dir / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "ignore")
            ppid = next(l for l in (pid_dir / "status").read_text().splitlines()
                        if l.startswith("PPid:")).split()[1]
        except (OSError, StopIteration, UnicodeDecodeError):
            continue
        if "supertux_bot/bot.py" in cmd and ppid == "1":
            try:
                os.kill(int(pid_dir.name), signal.SIGKILL)
                killed += 1
            except OSError:
                pass
    if killed:
        print("[coverage] reaped %d orphaned engine process(es)" % killed, flush=True)

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=12, help="seeds; each yields one run per behaviour")
    ap.add_argument("--duration", type=float, default=6.0)
    ap.add_argument("--turbo-hz", type=int, default=720)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-reap", action="store_true",
                    help="skip the orphaned-engine sweep (default: reap)")
    ap.add_argument("--seed-offset", type=int, default=500)
    ap.add_argument("--out", default="runs_cov_v1")
    ap.add_argument("--level", default="data/levels/world1/welcome_antarctica.stl")
    ap.add_argument("--behaviours", default="", help="comma list; default all")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if not args.no_reap:
        reap_orphan_engines()

    data = ROOT / "data" / "supertux_l1_96_16"
    seeds = seed_positions(args.n, data / "states" / "train", seed_offset=args.seed_offset)
    if not seeds:
        raise SystemExit("no seeds")
    wanted = [b.strip() for b in args.behaviours.split(",") if b.strip()] or list(BEHAVIOURS)
    missing = [b for b in wanted if b not in BEHAVIOURS]
    if missing:
        raise SystemExit("unknown behaviours: %s (have %s)" % (missing, list(BEHAVIOURS)))
    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    sdir = out / "scripts"
    sdir.mkdir(parents=True, exist_ok=True)
    scripts = {}
    for b in wanted:
        p = sdir / ("%s.txt" % b)
        p.write_text(BEHAVIOURS[b])
        scripts[b] = p
    (out / "seeds.json").write_text(json.dumps(seeds, indent=1))
    print("coverage: %d seeds x %d behaviours = %d runs -> %s"
          % (len(seeds), len(scripts), len(seeds) * len(scripts), out))
    if args.dry_run:
        for s in seeds[:3]:
            print("  spawn (%d, %d) from %s frame %d" % (s["x"], s["y"], s["run"], s["idx"]))
        for b, p in scripts.items():
            print("  %-12s %s" % (b, p.read_text().replace("\n", " | ")))
        return 0

    jobs = [(s, b, sc) for s in seeds for b, sc in scripts.items()]

    def one(job):
        s, bev, sc = job
        logdir = out / ("%s_%04d_%s" % (s["run"], s["idx"], bev))
        if (logdir / "frames.npy").is_file() and (logdir / "capture_ticks.txt").is_file():
            return True
        cmd = [
            sys.executable, str(ROOT / "supertux_bot" / "session.py"),
            "--level", args.level,
            "--duration", str(args.duration),
            "--offscreen", "--turbo-hz", str(args.turbo_hz),
            "--spawn-pos", "%d,%d" % (round(s["x"]), round(s["y"])),
            "--script-file", str(sc),
            "--goal", "none",
            "--logdir", str(logdir),
            "--frames-npy", str(logdir / "frames.npy"),
        ]
        print("[cov] %-12s %s" % (bev, logdir.name), flush=True)
        r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        return r.returncode == 0 and (logdir / "frames.npy").is_file()

    from concurrent.futures import ThreadPoolExecutor
    ok = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for res in ex.map(one, jobs):
            ok += int(bool(res))
    print("coverage done: %d/%d runs recorded" % (ok, len(jobs)))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
