#!/usr/bin/env python3
"""Produce one highlighted mp4 per mechanic from the captured level-1 runs.

- Event mechanics: clips centered on logged events (stomp, block_hit, coin,
  death, damage), labeled and slowed to 0.6x.
- Locomotion mechanics: clips from scripted pattern runs (walkrun, zigzag,
  walkleft, jumpleft, jumpmix), labeled.

Output: out/highlights/<mechanic>.mp4
"""

import argparse
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
NUM = re.compile(r"-?\d+$")


def ready_tick(log):
    m = re.search(r"READY (\d+)", log)
    return int(m.group(1)) if m else 0


def event_clips(runs, kind, per_kind, out_dir):
    clips = []
    for r in runs:
        root = ROOT / r
        if not root.exists():
            continue
        for run in sorted(root.iterdir()):
            v, log = run / "video.mp4", run / "bot.log"
            if not v.exists() or not log.exists():
                continue
            try:
                txt = log.read_text(errors="ignore")
            except OSError:
                continue
            t0 = ready_tick(txt)
            for line in txt.splitlines():
                if not line.startswith("EVENT "):
                    continue
                parts = line.split()
                if parts[1] != kind:
                    continue
                nums = [int(p) for p in parts[2:] if NUM.fullmatch(p)]
                if not nums:
                    continue
                t = (nums[0] - t0) / 60.0
                lead = 0.9
                dur = 2.0
                if kind == "death":
                    # start from the last logged ground contact before the fall
                    last_g = None
                    for dl in txt.splitlines():
                        m = re.match(r"f(\d+) .*? g=([01])", dl)
                        if m and int(m.group(1)) < nums[0] and m.group(2) == "1":
                            last_g = int(m.group(1))
                    if last_g is not None:
                        lead = min(4.5, max(0.9, (nums[0] - last_g) / 60.0 + 0.5))
                    dur = min(6.0, lead + 1.2)
                if lead * 0.9 <= t <= 40:
                    out = out_dir / f"{kind}_{len(clips):02d}.mp4"
                    where = ""
                    if kind == "death" and len(nums) >= 3:
                        rx = nums[1]
                        where = " respawn@" + ("start" if rx < 300 else f"x={rx}")
                    label = f"{kind.upper()}{where}  {run.name[:20]}"
                    cmd = ["ffmpeg", "-y", "-loglevel", "error",
                           "-ss", f"{max(0.0, t - lead):.2f}", "-t", f"{dur}", "-i", str(v),
                           "-vf", f"setpts=1.6*PTS,fps=20,scale=480:360:flags=neighbor,"
                                  f"drawtext=fontfile={FONT}:text='{label}':x=8:y=8:fontsize=20:"
                                  f"fontcolor=yellow:box=1:boxcolor=black@0.6",
                           "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20",
                           "-pix_fmt", "yuv420p", str(out)]
                    subprocess.run(cmd, check=False)
                    if out.exists():
                        clips.append(out)
                    if len(clips) >= per_kind:
                        return clips
    return clips


def pattern_clips(pattern, per_kind, out_dir):
    if pattern in ("walkleft", "jumpleft"):
        roots = [ROOT / "runs_l1_back"]
    else:
        roots = [ROOT / "runs_l1_patterns", ROOT / "runs_l1_sparse", ROOT / "runs_l1_back"]
    run_dirs = []
    for root in roots:
        run_dirs += sorted(root.glob(f"{pattern}_*"))
    clips = []
    for run in run_dirs:
        v = run / "video.mp4"
        if not v.exists():
            continue
        out = out_dir / f"{pattern}_{len(clips):02d}.mp4"
        label = f"{pattern.upper()}  {run.name[:24]}"
        start = "0.4" if pattern in ("walkleft", "jumpleft") else "2.0"
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-ss", start, "-t", "2.8", "-i", str(v),
               "-vf", f"setpts=1.4*PTS,fps=20,scale=480:360:flags=neighbor,"
                      f"drawtext=fontfile={FONT}:text='{label}':x=8:y=8:fontsize=20:"
                      f"fontcolor=cyan:box=1:boxcolor=black@0.6",
               "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20",
               "-pix_fmt", "yuv420p", str(out)]
        subprocess.run(cmd, check=False)
        if out.exists():
            clips.append(out)
        if len(clips) >= per_kind:
            break
    return clips


def concat(clips, dest):
    if not clips:
        return False
    lst = dest.parent / (dest.stem + "_list.txt")
    lst.write_text("".join(f"file '{c}'\n" for c in clips))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", str(lst), "-c", "copy", str(dest)], check=False)
    return dest.exists()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=4)
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default="out/highlights")
    args = ap.parse_args()
    out = ROOT / args.out
    tmp = out / "_clips"
    tmp.mkdir(parents=True, exist_ok=True)

    runs = ["runs_l1", "runs_l1_goals", "runs_l1_enemies", "runs_l1_sparse",
            "runs_l1_highlights"]
    kinds = args.only.split(",") if args.only else ["stomp", "block_hit", "coin", "death", "damage"]
    for kind in kinds:
        clips = event_clips(runs, kind, args.per, tmp)
        dest = out / f"{kind}.mp4"
        ok = concat(clips, dest)
        print(f"{kind}: {len(clips)} clips -> {dest if ok else 'none'}")

    patterns = ["walkrun", "zigzag", "walkleft", "jumpleft", "jumpmix"] if not args.only else []
    for pat in patterns:
        clips = pattern_clips(pat, args.per, tmp)
        dest = out / f"{pat}.mp4"
        ok = concat(clips, dest)
        print(f"{pat}: {len(clips)} clips -> {dest if ok else 'none'}")


if __name__ == "__main__":
    main()
