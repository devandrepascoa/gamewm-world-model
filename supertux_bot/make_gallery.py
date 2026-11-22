#!/usr/bin/env python3
"""Cut short clips centered on logged interaction events and concat them.

    python supertux_bot/make_gallery.py --out out/mechanics_gallery.mp4
"""

import argparse
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NUM = re.compile(r"-?\d+$")


def parse_events(log_path):
    try:
        text = Path(log_path).read_text(errors="ignore")
    except FileNotFoundError:
        return None, []
    m = re.search(r"READY (\d+)", text)
    ready = int(m.group(1)) if m else 0
    events = []
    for line in text.splitlines():
        if not line.startswith("EVENT "):
            continue
        parts = line.split()
        kind = parts[1]
        nums = [int(p) for p in parts[2:] if NUM.fullmatch(p)]
        if not nums:
            continue
        events.append((kind, nums[0]))
    return ready, events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["runs_l1", "runs_l1_goals",
                                                  "runs_l1_patterns", "runs_l1_sweep"])
    ap.add_argument("--out", default="out/mechanics_gallery.mp4")
    ap.add_argument("--per-kind", type=int, default=4)
    args = ap.parse_args()

    picks = {}
    for r in args.runs:
        root = ROOT / r
        if not root.exists():
            continue
        for run in sorted(root.iterdir()):
            video = run / "video.mp4"
            log = run / "bot.log"
            if not video.exists() or not log.exists():
                continue
            ready, events = parse_events(log)
            for kind, frame in events:
                if len(picks.get(kind, [])) >= args.per_kind * 4:
                    continue
                t = (frame - ready) / 60.0
                if 0.3 <= t <= 40.0:
                    picks.setdefault(kind, []).append((video, t, run.name))

    clips = []
    tmp = ROOT / "out" / "_gallery"
    tmp.mkdir(parents=True, exist_ok=True)
    i = 0
    for kind, items in sorted(picks.items()):
        for video, t, name in items[: args.per_kind]:
            i += 1
            out = tmp / f"{i:03d}_{kind}.mp4"
            label = f"{kind}  ({name[:22]})"
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error",
                 "-ss", f"{max(0.0, t - 1.0):.2f}", "-t", "2.4", "-i", str(video),
                 "-vf",
                 f"scale=480:360:flags=neighbor,"
                 f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:"
                 f"text='{label}':x=8:y=8:fontsize=18:fontcolor=yellow:box=1:boxcolor=black@0.6",
                 "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20",
                 "-pix_fmt", "yuv420p", str(out)],
                check=False,
            )
            if out.exists():
                clips.append(out)

    if not clips:
        print("no event clips found")
        return
    lst = tmp / "list.txt"
    lst.write_text("".join(f"file '{c}'\n" for c in clips))
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat",
                    "-safe", "0", "-i", str(lst), "-c", "copy", str(out)], check=False)
    print(f"{len(clips)} clips -> {out}")
    for kind in sorted(picks):
        print(f"  {kind}: {len(picks[kind])} events available")


if __name__ == "__main__":
    main()
