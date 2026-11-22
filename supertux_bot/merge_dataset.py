#!/usr/bin/env python3
"""Merge a separately-built dataset directory into the main one.

Moves shards/actions/states/valid per split and appends manifest entries,
deduping by run name. Used to add the enemy-sweep runs without re-decoding.
"""

import argparse
import json
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    src_manifest = json.loads((src / "manifest.json").read_text())
    dst_manifest = json.loads((dst / "manifest.json").read_text())

    moved = 0
    for sub in ("shards", "actions", "states", "valid"):
        for split in ("train", "test"):
            sd = src / sub / split
            dd = dst / sub / split
            if not sd.exists():
                continue
            dd.mkdir(parents=True, exist_ok=True)
            for f in sd.iterdir():
                target = dd / f.name
                if not target.exists():
                    shutil.move(str(f), str(target))
                    moved += 1

    have = {l["name"] for l in dst_manifest["levels"]}
    for l in src_manifest["levels"]:
        if l["name"] not in have:
            dst_manifest["levels"].append(l)
    (dst / "manifest.json").write_text(json.dumps(dst_manifest, indent=1))
    print(f"merged {moved} files, {len(src_manifest['levels'])} manifest entries")


if __name__ == "__main__":
    main()
