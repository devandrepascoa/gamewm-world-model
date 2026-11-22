#!/usr/bin/env python3
"""Verify the built SuperTux dataset and write reports/dataset.md.

Checks shard shapes, action alignment, per-world coverage, and split balance.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/supertux")
    ap.add_argument("--out", default="reports/dataset.md")
    args = ap.parse_args()

    root = Path(args.data)
    manifest = json.loads((root / "manifest.json").read_text())
    width, height = manifest["width"], manifest["height"]

    rows = []
    problems = []
    for lvl in manifest["levels"]:
        name, split = lvl["name"], lvl["split"]
        shard_path = root / "shards" / split / f"{name}.npy"
        act_path = root / "actions" / split / f"{name}.npy"
        frames = np.load(shard_path, mmap_mode="r")
        actions = np.load(act_path, mmap_mode="r") if act_path.exists() else None
        ok_shape = frames.ndim == 4 and frames.shape[1:] == (height, width, 3)
        ok_act = actions is not None and len(actions) == len(frames)
        if not ok_shape:
            problems.append(f"{name}: bad frame shape {frames.shape}")
        if not ok_act:
            problems.append(f"{name}: action length {None if actions is None else len(actions)} vs {len(frames)}")
        cov = lvl.get("action_coverage", 0.0)
        rows.append(
            {
                "name": name,
                "split": split,
                "frames": int(len(frames)),
                "coverage": cov,
                "finished": lvl.get("finished", False),
                "world": name.split("__")[0],
            }
        )

    by_world = defaultdict(lambda: {"levels": 0, "frames": 0, "finished": 0})
    for r in rows:
        w = by_world[r["world"]]
        w["levels"] += 1
        w["frames"] += r["frames"]
        w["finished"] += int(r["finished"])

    splits = Counter(r["split"] for r in rows)
    total_frames = sum(r["frames"] for r in rows)
    total_min = total_frames / manifest["fps"] / 60.0
    finished = sum(1 for r in rows if r["finished"])

    lines = [
        "# SuperTux dataset",
        "",
        f"- resolution: **{width}x{height}**, {manifest['fps']} fps",
        f"- levels: **{len(rows)}** ({splits['train']} train / {splits['test']} test)",
        f"- frames: **{total_frames:,}** (~{total_min:.1f} minutes of gameplay)",
        f"- bot-finished levels: **{finished}/{len(rows)}**",
        f"- problems: **{len(problems)}**",
        "",
        "## Per world",
        "",
        "| world | levels | frames | finished |",
        "|---|---|---|---|",
    ]
    for world in sorted(by_world):
        w = by_world[world]
        lines.append(f"| {world} | {w['levels']} | {w['frames']:,} | {w['finished']} |")
    if problems:
        lines += ["", "## Problems", ""] + [f"- {p}" for p in problems[:40]]
    lines += [
        "",
        "## Notes",
        "",
        "- Shards: `shards/<split>/<level>.npy`, uint8 `(T, H, W, 3)`.",
        "- Actions: `actions/<split>/<level>.npy`, int64 `(T,)`; bit 0 left, 1 right,",
        "  2 jump, 3 action(run), 4 down, 5 up.",
        "- Split is by level (deterministic sorted tail), never by frame.",
    ]
    text = "\n".join(lines) + "\n"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text)
    print(text)
    if problems:
        print(f"{len(problems)} problems; see report")


if __name__ == "__main__":
    main()
