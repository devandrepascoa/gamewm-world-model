"""Convert raw MineRL recordings into uint8 ``.npy`` shards at one or more sizes.

Each ``recording.mp4`` becomes one contiguous clip. The test split is a
deterministic tail fraction of the sorted recording list (the MineRL Navigate
zip does not ship a split).

Usage::

    python -m gamewm.data.preprocess --raw data/raw/extracted --out data --sizes 32 64
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov", ".webm"}


def decode_video(path, size, target_fps=None):
    cap = cv2.VideoCapture(str(path))
    native = cap.get(cv2.CAP_PROP_FPS) or 20.0
    step = max(1, int(round(native / target_fps))) if target_fps else 1
    frames = []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            frame = cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        i += 1
    cap.release()
    return np.stack(frames) if frames else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", default="data")
    ap.add_argument("--sizes", type=int, nargs="+", default=[32, 64])
    ap.add_argument("--fps", type=float, default=None, help="target fps (default: native)")
    ap.add_argument("--test-frac", type=float, default=0.2)
    args = ap.parse_args()

    raw = Path(args.raw)
    videos = sorted(p for p in raw.rglob("*") if p.suffix.lower() in VIDEO_EXTS)
    if not videos:
        raise SystemExit(f"no videos under {raw}")

    sizes = sorted(args.sizes)
    base = max(sizes)
    for size in sizes:
        for split in ("train", "test"):
            (Path(args.out) / f"shards{size}" / split).mkdir(parents=True, exist_ok=True)
    manifest = {str(s): {"size": s, "clips": []} for s in sizes}

    n = len(videos)
    n_test = max(1, int(round(n * args.test_frac)))
    for idx, v in enumerate(videos):
        split = "test" if idx >= n - n_test else "train"
        frames = decode_video(v, base, args.fps)
        if frames is None or len(frames) < 16:
            print(f"skip {v.name}: too short ({0 if frames is None else len(frames)} frames)")
            continue
        stem = v.relative_to(raw).parent.as_posix().replace("/", "_")
        for size in sizes:
            f = frames
            if size != base:
                f = np.stack(
                    [
                        cv2.resize(fr, (size, size), interpolation=cv2.INTER_AREA)
                        for fr in frames
                    ]
                )
            name = f"shards{size}/{split}/{stem}.npy"
            np.save(Path(args.out) / name, f)
            manifest[str(size)]["clips"].append(
                {
                    "path": name,
                    "split": split,
                    "frames": int(len(f)),
                    "source": v.relative_to(raw).as_posix(),
                }
            )
        print(f"[{idx + 1}/{n}] {split:5s} {len(frames):5d} frames  {stem}")

    for size in sizes:
        (Path(args.out) / f"shards{size}" / "manifest.json").write_text(
            json.dumps(manifest[str(size)], indent=1)
        )
    print(f"done: {n} recordings -> {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
