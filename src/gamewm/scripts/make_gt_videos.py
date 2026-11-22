#!/usr/bin/env python3
"""Write ground-truth and short clips into a run's samples dir (no retraining, no model calls).

    GAMEWM_ROOT=<repo> python -m gamewm.scripts.make_gt_videos --out data/ckpt/edm96_prelim --step 7500
    GAMEWM_ROOT=<repo> python -m gamewm.scripts.make_gt_videos --out data/ckpt/edm96_prelim --all --short
    GAMEWM_ROOT=<repo> python -m gamewm.scripts.make_gt_videos --out data/ckpt/edm96_prelim --watch --interval 60

Emits ``gt_<step>_ctx<K>_3s.mp4`` / ``train_gt_<step>_ctx<K>_3s.mp4`` using the trainer's
deterministic media-context policy (the frames are dataset captures: the step only names the
files), and with ``--short`` the ``short_<step>_ctx0_12f.mp4`` 0.75 s GT|MODEL loops derived
from existing ``compare_*_ctx0`` clips. Idempotent: existing outputs are skipped, and
``--watch`` re-runs every ``--interval`` seconds so new media steps stay complete.
"""
import argparse
import os
import re
import time
from pathlib import Path

import numpy as np

from gamewm.train import edm96_train


def _compare_steps(smp):
    """Sorted steps that have a ctx0 GT|MODEL compare clip."""
    steps = set()
    for f in smp.glob("compare_step*_ctx0_3s.mp4"):
        m = re.match(r"compare_step(\d+)_ctx0_3s\.mp4$", f.name)
        if m:
            steps.add(int(m.group(1)))
    return sorted(steps)


def _write_gts(smp, root, step, cfg):
    for split, prefix in (("test", "gt"), ("train", "train_gt")):
        for i, sel in enumerate(
                edm96_train.choose_media_contexts(cfg, root, cfg.media_horizon, split=split)):
            fn = "%s_%07d_ctx%d_3s.mp4" % (prefix, step, i)
            out = smp / fn
            if out.exists():
                continue
            fr = np.load(root / "shards" / split / (sel["name"] + ".npy"))
            s0 = int(sel["s0"])
            frames = [np.asarray(fr[s0 + 4 + j]) for j in range(cfg.media_horizon)]
            edm96_train._write_video(frames, out)
            print("wrote", fn, sel["name"], "s0", s0, flush=True)


def _write_shorts(smp, steps, n_frames, from_end):
    for st in steps:
        cmp_path = smp / ("compare_step%07d_ctx0_3s.mp4" % st)
        if not cmp_path.exists():
            continue
        out = smp / ("short_%07d_ctx0_%df.mp4" % (st, n_frames))
        if out.exists() and out.stat().st_mtime >= cmp_path.stat().st_mtime:
            continue
        edm96_train.write_short_clip(cmp_path, out, n_frames=n_frames, from_end=from_end)
        print("wrote", out.name, flush=True)


def one_pass(smp, root, cfg, steps, short, n_frames, from_end):
    if steps is None:
        steps = _compare_steps(smp)
    for st in steps:
        _write_gts(smp, root, st, cfg)
    if short:
        _write_shorts(smp, steps, n_frames, from_end)
    return steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="run output dir (samples/ is written under it)")
    ap.add_argument("--step", type=int, default=None,
                    help="step to name the GT clips after (default: latest compare step)")
    ap.add_argument("--all", action="store_true",
                    help="write GT clips for every step present in compare_step*_ctx0_3s.mp4")
    ap.add_argument("--short", action="store_true", help="derive short_* clips from compare_*_ctx0")
    ap.add_argument("--short-n", type=int, default=12, help="frames in the short clip (12 = 0.75 s)")
    ap.add_argument("--short-from", choices=["start", "end"], default="start",
                    help="trim the head (default) or the tail of the compare clip")
    ap.add_argument("--watch", action="store_true",
                    help="keep samples/ in sync, one pass every --interval seconds")
    ap.add_argument("--interval", type=float, default=60.0)
    ap.add_argument("--horizon", type=int, default=48)
    ap.add_argument("--contexts", type=int, default=2)
    args = ap.parse_args()
    root = Path(os.environ.get("GAMEWM_ROOT", Path.cwd())) / "data" / "supertux_l1_96_16"
    out = Path(args.out)
    smp = out / "samples"
    smp.mkdir(parents=True, exist_ok=True)
    cfg = edm96_train.TrainConfig(media_horizon=args.horizon, media_contexts=args.contexts)
    if args.step is not None:
        steps = [args.step]
    elif args.all:
        steps = None
    else:
        have = _compare_steps(smp)
        if not have:
            raise SystemExit("no compare_step*_ctx0_3s.mp4 in %s; pass --step" % smp)
        steps = [have[-1]]
    if not args.watch:
        one_pass(smp, root, cfg, steps, args.short, args.short_n, args.short_from == "end")
        return
    while True:
        try:
            one_pass(smp, root, cfg, steps, args.short, args.short_n, args.short_from == "end")
        except Exception as e:  # a torn/new file must not kill the watcher
            print("watch error:", e, flush=True)
        time.sleep(max(5.0, float(args.interval)))


if __name__ == "__main__":
    main()
