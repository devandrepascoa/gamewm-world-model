"""Generate counterfactual paired branches from the SAME spawn state.

For each seed (x, y) taken from the recorded runs, spawn Tux exactly there and record one short
session per branch -- LEFT / RIGHT / JUMP / NOOP -- so the model finally sees identical frames
followed by four different commands.

Every branch starts with a NOOP prefix (``PREFIX_TICKS``), so the spawn state is identical and
visible for a few ticks before the intervention; divergence starts exactly at the prefix end.

Uses only what already exists: the engine's ``--spawn-pos`` (integers, X,Y), the bot's
``--script-file`` (``tick mask`` lines) and ``session.py`` as runner/recorder with ``--capture``.

    python supertux_bot/make_paired_branches.py --n 5 --dry-run
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MASK_LEFT, MASK_RIGHT, MASK_JUMP = 1, 2, 4

#: shared NOOP prefix, in bot ticks, before the branch key is pressed
PREFIX_SECONDS = 5.0

BRANCHES = {
    "left":  "0 0\n%.2fs %d\n" % (PREFIX_SECONDS, MASK_LEFT),
    "right": "0 0\n%.2fs %d\n" % (PREFIX_SECONDS, MASK_RIGHT),
    "jump":  "0 0\n%.2fs %d\n%.2fs 0\n" % (PREFIX_SECONDS, MASK_JUMP, PREFIX_SECONDS + 0.6),
    "noop":  "0 0\n",
}


def seed_positions(n, states_dir, bins=20):
    """Pick ``n`` spawn positions spread across the level's x extent."""
    states_dir = Path(states_dir)
    runs = sorted(p.stem for p in states_dir.glob("*.npy"))
    if not runs:
        raise SystemExit("no states in %s" % states_dir)
    pool = []
    for name in runs:
        st = np.load(states_dir / (name + ".npy"), mmap_mode="r")
        if len(st) < 40:
            continue
        step = max(1, len(st) // 60)
        for i in range(5, len(st) - 5, step):
            x, y = float(st[i, 0]), float(st[i, 1])
            vx = float(st[i, 2]) if st.shape[1] > 2 else 0.0
            on_ground = float(st[i, 4]) if st.shape[1] > 4 else 1.0
            # flat, standing, mid-level: a 0.5 s walk either way must not end in a pit
            if on_ground < 0.5 or abs(vx) > 60.0 or not (600.0 < x < 7800.0):
                continue
            pool.append((x, y, name, i))
        if len(pool) > 400000:
            break
    if not pool:
        raise SystemExit("no candidate positions")
    xs = np.array([p[0] for p in pool])
    edges = np.linspace(xs.min(), xs.max() + 1e-6, bins + 1)
    per = max(1, n // bins)
    rng = np.random.default_rng(0)
    seeds = []
    for b in range(bins):
        idx = np.flatnonzero((xs >= edges[b]) & (xs < edges[b + 1]))
        if len(idx) == 0:
            continue
        for j in rng.choice(idx, size=min(per, len(idx)), replace=False):
            x, y, name, i = pool[int(j)]
            seeds.append({"run": name, "idx": int(i), "x": round(x, 1), "y": round(y, 1)})
    rng.shuffle(seeds)
    return seeds[:n]


def write_scripts(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, body in BRANCHES.items():
        p = out_dir / ("branch_%s.txt" % name)
        p.write_text(body)
        paths[name] = p
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=400, help="number of seeds (each becomes 4 runs)")
    ap.add_argument("--duration", type=float, default=4.0, help="seconds per branch")
    ap.add_argument("--turbo-hz", type=int, default=720)
    ap.add_argument("--out", default="runs_pairs")
    ap.add_argument("--level", default="data/levels/world1/welcome_antarctica.stl")
    ap.add_argument("--workers", type=int, default=4, help="parallel engine runs")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    data = ROOT / "data" / "supertux_l1_96_16"
    seeds = seed_positions(args.n, data / "states" / "train")
    if not seeds:
        raise SystemExit("no seeds found")
    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    scripts = write_scripts(out / "scripts")
    (out / "seeds.json").write_text(json.dumps(seeds, indent=1))
    print("seeds: %d -> %d runs (%s)" % (len(seeds), len(seeds) * 4, out))

    if args.dry_run:
        for s in seeds[:5]:
            print("  spawn (%d, %d) from %s frame %d"
                  % (round(s["x"]), round(s["y"]), s["run"], s["idx"]))
        for k, v in scripts.items():
            print("  branch %-5s %s: %r" % (k, v.name, v.read_text().replace("\n", "|")))
        return 0

    runs = []
    jobs = [(s, branch, sc) for s in seeds for branch, sc in scripts.items()]

    def one(job):
        s, branch, sc = job
        logdir = out / ("%s_%03d_%s" % (s["run"], s["idx"], branch))
        if (logdir / "frames.npy").is_file() or (logdir / "video.mp4").is_file():
            return {"seed": s, "branch": branch, "logdir": str(logdir), "ok": True}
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
        print("[pair] %s %s" % (branch, logdir.name), flush=True)
        r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        ok = r.returncode == 0 and ((logdir / "frames.npy").is_file()
                                    or (logdir / "video.mp4").is_file())
        return {"seed": s, "branch": branch, "logdir": str(logdir), "ok": ok}

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=max(1, int(getattr(args, "workers", 1)))) as ex:
        for res in ex.map(one, jobs):
            runs.append(res)
    (out / "runs.json").write_text(json.dumps(runs, indent=1))
    ok = sum(1 for r in runs if r["ok"])
    print("done: %d/%d runs recorded" % (ok, len(runs)))
    return 0 if ok == len(runs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
