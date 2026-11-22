"""Build a representative SHORT-horizon render clip manifest (CPU-only).

Picks clips across distinct run families with only C+T valid frames, so the
h1..hT render metric is not limited to the long-span (enemies-only) cohort.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from gamewm.data.dataset import WindowDataset

ROOT = Path(__file__).resolve().parents[3]


def run_family(stem):
    toks = stem.split("_")
    if len(toks) > 2 and toks[0] == "runs" and toks[1] == "l1":
        return toks[2]
    return toks[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/clips_short_12.json")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--context", type=int, default=16)
    ap.add_argument("--target", type=int, default=4)
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--data-root", default=None,
                    help="dataset root (defaults to <repo>/data/supertux_l1_48)")
    args = ap.parse_args()
    C, T = args.context, args.target
    span = C + T
    root = (Path(args.data_root) if args.data_root
            else ROOT / "data" / "supertux_l1_48")
    split_dir = "train" if args.split == "val" else "test"
    ds = WindowDataset(str(root / "shards"), context=C, target=T,
                       files_split=split_dir, valid_root=str(root / "valid"),
                       valid_split=args.split, actions_root=str(root / "actions"),
                       use_event_weights=False, use_dedup=False)
    groups = defaultdict(list)
    for f in sorted(ds.files):
        vp = ds.valid_root / f.name
        if not vp.exists():
            continue
        valid = np.load(vp, mmap_mode="r")
        clip = np.load(f, mmap_mode="r")
        if len(clip) < span:
            continue
        starts = [s for s in range(0, len(clip) - span + 1)
                  if valid[s:s + span].all()]
        if not starts:
            continue
        groups[run_family(f.stem)].append(
            {"file": str(f), "start": int(starts[len(starts) // 2]),
             "run": f.stem})
    keys = sorted(groups)
    clips = []
    while len(clips) < args.limit:
        added = False
        for k in keys:
            if groups[k] and len(clips) < args.limit:
                clips.append(groups[k].pop(0))
                added = True
        if not added:
            break
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"need": span, "split": args.split,
                               "clips": clips}, indent=1))
    fams = {}
    for c in clips:
        fams[run_family(c["run"])] = fams.get(run_family(c["run"]), 0) + 1
    print(f"wrote {out} with {len(clips)} clips across {len(fams)} families: {fams}")


if __name__ == "__main__":
    main()
