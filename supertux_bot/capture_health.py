"""Diagnose recorded paired-branch runs before building a dataset.

Prints, per seed, what the capture actually produced: how many frames each branch has, when each
branch started moving (from telemetry), whether the four branches share a pre-intervention context,
and what the horizon is. Run this first when group acceptance drops -- it separates "the engine
did not move Tux" from "the alignment logic is wrong".

    python supertux_bot/capture_health.py --runs runs_pairs [--limit 20]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import build_pairs as BP


def seed_map(root: Path):
    seeds = {}
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        br = d.name.rsplit("_", 1)[-1]
        if br in BP.BRANCHES and (d / "frames.npy").is_file() and (d / "actions.csv").is_file():
            seeds.setdefault(d.name[: -(len(br) + 1)], {})[br] = d
    return seeds


def describe(paths):
    out = {}
    for br, d in paths.items():
        loaded = BP.load_run(d)
        if loaded is None:
            out[br] = None
            continue
        fr, times, rows = loaded
        x0, y0 = (rows[0, 2], rows[0, 3]) if len(rows) else (0.0, 0.0)
        moved = np.flatnonzero((np.abs(rows[:, 2] - x0) > 2.0) | (np.abs(rows[:, 3] - y0) > 2.0))
        t_move = float(rows[int(moved[0]), 7]) - float(rows[0, 7]) if len(moved) else None
        out[br] = {"frames": len(fr), "rows": len(rows), "x0": x0, "xN": rows[-1, 2],
                   "y0": y0, "yN": rows[-1, 3], "move_s": t_move,
                   "dur_s": float(rows[-1, 7] - rows[0, 7]) if len(rows) else 0.0}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", default="runs_pairs")
    ap.add_argument("--limit", type=int, default=15)
    args = ap.parse_args(argv)
    root = Path(args.runs).resolve()
    seeds = seed_map(root)
    complete = {k: v for k, v in seeds.items() if len(v) == 4}
    print("seeds: %d with data, %d complete" % (len(seeds), len(complete)))
    ok = 0
    for i, (seed, paths) in enumerate(sorted(complete.items())):
        res, why = BP.build_group(seed, paths, 0)
        ok += res is not None
        if i < args.limit or res is None and i < args.limit * 3:
            info = describe(paths)
            bits = []
            for br in BP.BRANCHES:
                d = info.get(br)
                if not d:
                    bits.append("%s:MISSING" % br)
                else:
                    mv = "-" if d["move_s"] is None else "%.2fs" % d["move_s"]
                    bits.append("%s:%df/%.1fs/mv%s" % (br[0], d["frames"], d["dur_s"], mv))
            print("  %-38s %s  -> %s" % (seed[-38:], " ".join(bits),
                                         "OK" if res else (why or "")[:60]))
    print("accepted: %d/%d" % (ok, len(complete)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
