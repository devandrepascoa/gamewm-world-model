#!/usr/bin/env python3
"""Highlight clips for power-up transitions and big/fire Tux walking."""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
NUM = re.compile(r"-?\d+$")


def ready_tick(log):
    m = re.search(r"READY (\d+)", Path(log).read_text(errors="ignore"))
    return int(m.group(1)) if m else 0


def cut(video, t0, dur, label, out, slow=1.5):
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{max(0.0, t0):.2f}",
         "-t", f"{dur}", "-i", str(video), "-vf",
         f"setpts={slow}*PTS,fps=20,scale=480:360:flags=neighbor,"
         f"drawtext=fontfile={FONT}:text='{label}':x=8:y=8:fontsize=20:"
         f"fontcolor=yellow:box=1:boxcolor=black@0.6",
         "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20",
         "-pix_fmt", "yuv420p", str(out)], check=False)


def concat(clips, dest):
    lst = dest.parent / (dest.stem + "_list.txt")
    lst.write_text("".join(f"file '{c}'\n" for c in clips))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat",
                    "-safe", "0", "-i", str(lst), "-c", "copy", str(dest)], check=False)


def main():
    out = ROOT / "out" / "highlights"
    tmp = out / "_trans"
    tmp.mkdir(parents=True, exist_ok=True)

    clips = {"0_1": [], "1_2": []}
    for run in sorted((ROOT / "runs_l1_trans").iterdir()):
        log = run / "bot.log"
        vid = run / "video.mp4"
        if not log.exists() or not vid.exists():
            continue
        t0 = ready_tick(log)
        for line in log.read_text(errors="ignore").splitlines():
            if not line.startswith("EVENT transform "):
                continue
            parts = line.split()
            nums = [p for p in parts[2:] if NUM.fullmatch(p)]
            if not nums:
                continue
            frame = int(nums[0])
            direction = next((p for p in parts if "->" in p), "").replace("->", "_")
            if direction not in clips:
                continue
            if len(clips[direction]) >= 5:
                continue
            t = (frame - t0) / 60.0
            if t < 1.0 or t > 60:
                continue
            label = "SMALL->BIG (egg)" if direction == "0_1" else "BIG->FIRE (flower)"
            f = tmp / f"{direction}_{len(clips[direction])}.mp4"
            cut(vid, t - 1.6, 3.2, label, f)
            if f.exists():
                clips[direction].append(f)

    for d, name in (("0_1", "transition_small_to_big.mp4"),
                    ("1_2", "transition_big_to_fire.mp4")):
        dest = out / name
        concat(clips[d], dest)
        print(f"{name}: {len(clips[d])} clips")

    # big Tux and fire Tux walking montage
    walk = []
    for src, label, limit in ((ROOT / "runs_l1_bigwalk", "BIG TUX", 4),
                              (ROOT / "runs_l1_power", "FIRE TUX", 4)):
        n = 0
        for run in sorted(src.iterdir()):
            if not (run / "video.mp4").exists():
                continue
            if src.name == "runs_l1_power" and not run.name.startswith("fire_"):
                continue
            f = tmp / f"walk_{label.replace(' ', '_')}_{n}.mp4"
            cut(run / "video.mp4", 1.2, 2.6, f"{label} walking", f, slow=1.3)
            if f.exists():
                walk.append(f)
                n += 1
            if n >= limit:
                break
    dest = out / "big_and_fire_tux_walking.mp4"
    concat(walk, dest)
    print(f"big_and_fire_tux_walking.mp4: {len(walk)} clips")


if __name__ == "__main__":
    main()
