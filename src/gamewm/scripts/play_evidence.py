"""Generate paired action-evidence clips from the same checkpoint/seed clip/noise.

Runs four headless play sessions (LEFT, RIGHT, JUMP, NOOP) with identical seed, start
frame and sampler noise, then writes:

    reports/demo/{left,right,jump,noop}.mp4        (+ .masks.json)
    reports/demo/left_vs_right.mp4                 (two-panel, labeled)
    reports/demo/jump_vs_noop.mp4                  (two-panel, labeled)
    reports/demo/*_sheet.png                       (contact sheets for visual inspection)
    reports/demo/action_evidence.json              (mask logs + displacement stats)

    python -m gamewm.scripts.play_evidence --ckpt data/ckpt/l1_clean60k/last.pt \
        --chunks 14 --start 120 --seed 0

This is the artifact that shows whether the model's motion visibly responds to actions.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

PAIRS = (("left", "right", "left_vs_right"), ("jump", "noop", "jump_vs_noop"))


def run_script(name, args, out_dir):
    out = out_dir / f"{name}.mp4"
    masks = out_dir / f"{name}.masks.json"
    cmd = [sys.executable, "-m", "gamewm.scripts.play", "--headless",
           "--ckpt", args.ckpt, "--chunks", str(args.chunks), "--seed", str(args.seed),
           "--start", str(args.start), "--action-script", name,
           "--out", str(out), "--masks-out", str(masks), "--scale", str(args.scale)]
    if args.clip_file:
        cmd += ["--clip-file", args.clip_file]
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return out, masks


def read_video(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    return frames


def label(frame, text):
    img = frame.copy()
    cv2.putText(img, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 255, 80), 1, cv2.LINE_AA)
    return img


def write_video(path, frames, fps=20):
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise SystemExit(f"cannot open writer {path}")
    for fr in frames:
        writer.write(fr)
    writer.release()


def pairwise_shift(frames, chunk_frames, scale):
    """Mean background (dx, dy) per chunk boundary via phase correlation, in source pixels."""
    small = []
    for fr in frames[::chunk_frames]:
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        g = cv2.resize(g, (48, 36), interpolation=cv2.INTER_AREA)
        small.append(g)
    win = cv2.createHanningWindow((48, 36), cv2.CV_32F)
    dxs, dys, corrs = [], [], []
    for a, b in zip(small[:-1], small[1:]):
        (dx, dy), resp = cv2.phaseCorrelate(a, b, win)
        dxs.append(dx)
        dys.append(dy)
        corrs.append(resp)
    return (float(np.mean(dxs)) if dxs else 0.0,
            float(np.mean(dys)) if dys else 0.0,
            float(np.mean(corrs)) if corrs else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="data/ckpt/l1_clean60k/last.pt")
    ap.add_argument("--clip-file", default=None)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunks", type=int, default=14)
    ap.add_argument("--scale", type=int, default=10)
    ap.add_argument("--out-dir", default="reports/demo")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    produced = {}
    for name in ("left", "right", "jump", "noop"):
        produced[name] = run_script(name, args, out_dir)

    evidence = {"ckpt": args.ckpt, "seed": args.seed, "start": args.start,
                "chunks": args.chunks, "clips": {}}
    frames = {name: read_video(p) for name, (p, _m) in produced.items()}
    masks = {name: json.loads(m.read_text()) for name, (_p, m) in produced.items()}
    for name in frames:
        evidence["clips"][name] = {"video": str(produced[name][0]),
                                   "masks": masks[name],
                                   "shift_dx_dy_corr": pairwise_shift(frames[name], 4, args.scale)}

    for a, b, combined in PAIRS:
        n = min(len(frames[a]), len(frames[b]))
        pair_frames = []
        for i in range(n):
            fa, fb = label(frames[a][i], a.upper()), label(frames[b][i], b.upper())
            pair_frames.append(np.hstack([fa, fb]))
        out = out_dir / f"{combined}.mp4"
        write_video(out, pair_frames)
        (out_dir / f"{combined}.masks.json").write_text(json.dumps(
            {"ckpt": args.ckpt, "seed": args.seed, "start": args.start, "chunks": args.chunks,
             a: masks[a], b: masks[b]}, indent=1))
        evidence["clips"][combined] = {"video": str(out), "panels": [a, b],
                                       "fake_masks": "not applicable"}

    # contact sheets (one column per 4th chunk) for quick visual inspection
    for name in frames:
        idx = list(range(0, len(frames[name]), 4))[:4]
        sheet = np.hstack([label(frames[name][i], f"{name} chunk {i // 4}") for i in idx])
        cv2.imwrite(str(out_dir / f"{name}_sheet.png"), sheet)

    (out_dir / "action_evidence.json").write_text(json.dumps(evidence, indent=1))
    print(json.dumps({k: v for k, v in evidence["clips"].items()
                      if "shift_dx_dy_corr" in v}, indent=1))
    print("wrote", out_dir / "action_evidence.json")
    for a, b, combined in PAIRS:
        print(f"pair: {out_dir / (combined + '.mp4')}")


if __name__ == "__main__":
    main()
