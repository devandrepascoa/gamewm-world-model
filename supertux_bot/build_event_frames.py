#!/usr/bin/env python3
"""Extract frame-localized event annotations for the weighted sampler.

Only frame-stamped EVENT lines are used (old-format lines without a game tick
cannot be localized). Writes ``data/supertux_l1_48/event_frames.json``:

    {"<dataset_run_name>": [["transform_1_2", 1234], ["damage", 88], ...]}

and prints per-kind localization coverage against the manifest totals.
"""

import json
import re
from pathlib import Path

import numpy as np

ROOT = Path("data/supertux_l1_48")
OUT = ROOT / "event_frames.json"
INT = re.compile(r"-?\d+$")


def run_dir_map():
    m = {}
    for d in Path(".").glob("runs_*"):
        if not d.is_dir():
            continue
        for r in d.iterdir():
            if r.is_dir() and (r / "actions.csv").exists():
                m[f"{d.name}_{r.name}"] = r
    return m


def ready_tick(log_path):
    m = re.search(r"READY (\d+)", Path(log_path).read_text(errors="ignore"))
    return int(m.group(1)) if m else None


def parse_events(log_path, tick0, T):
    """Return list of (kind, frame_index) using only frame-stamped lines."""
    out = []
    for line in Path(log_path).read_text(errors="ignore").splitlines():
        if not line.startswith("EVENT "):
            continue
        parts = line.split()
        kind = parts[1]
        rest = parts[2:]
        if kind == "transform":
            direction = next((p for p in rest if "->" in p), None)
            nums = [p for p in rest if INT.fullmatch(p)]
            if direction is None or not nums:
                continue
            frame = int(nums[0])
            kind = "transform_" + direction.replace("->", "_")
        else:
            nums = [p for p in rest if INT.fullmatch(p)]
            if not nums:
                continue  # old-format line, not localizable
            frame = int(nums[0])
        idx = (frame - tick0) // 3
        if 0 <= idx < T:
            out.append([kind, int(idx)])
    return out


def main():
    man = json.loads((ROOT / "manifest.json").read_text())
    dirs = run_dir_map()
    events = {}
    kinds = {}
    for lvl in man["levels"]:
        if lvl.get("skipped"):
            continue
        name, split = lvl["name"], lvl["split"]
        rd = dirs.get(name)
        if rd is None or not (rd / "bot.log").exists():
            continue
        shard = ROOT / "shards" / split / f"{name}.npy"
        if not shard.exists():
            continue
        T = len(np.load(shard, mmap_mode="r"))
        ready = ready_tick(rd / "bot.log")
        if ready is None:
            continue
        tick0 = 3 * (ready // 3 + 1)
        ev = parse_events(rd / "bot.log", tick0, T)
        events[name] = ev
        for k, _ in ev:
            kinds[k] = kinds.get(k, 0) + 1
    OUT.write_text(json.dumps(events))
    runs_with = sum(1 for v in events.values() if v)
    print(f"annotated runs: {runs_with}/{len(events)} with at least one localized event")
    print("localized occurrences by kind:", dict(sorted(kinds.items())))

    # coverage against manifest totals (occurrence counts)
    totals = {}
    for lvl in man["levels"]:
        if lvl.get("skipped"):
            continue
        for k, v in lvl.get("events", {}).items():
            kk = k
            if k in ("transform_0_1", "transform_1_2", "transform_1_0",
                     "transform_2_1", "transform_0_2"):
                kk = "transform_*"
            totals[kk] = totals.get(kk, 0) + v
    loc = {}
    for k, v in kinds.items():
        kk = "transform_*" if k.startswith("transform_") else k
        loc[kk] = loc.get(kk, 0) + v
    print("localization coverage (localized/manifest):")
    for k in sorted(totals):
        t = totals.get(k, 0)
        l = loc.get(k, 0)
        pct = 100.0 * l / t if t else 0.0
        print(f"  {k:12s} {l:5d}/{t:5d}  {pct:5.1f}%")


if __name__ == "__main__":
    main()
