#!/usr/bin/env python3
"""Write ground-truth clips into a run's samples dir (what the data looks like, no model calls).

    GAMEWM_ROOT=<repo> python -m gamewm.scripts.make_gt_videos --out data/ckpt/edm96_prelim --step 8000

Emits ``gt_<step>_ctx<K>_3s.mp4`` (validation/preview cohort) and ``train_gt_<step>_ctx<K>_3s.mp4``
(training split) using the same deterministic context policy as the trainer's media writer.
"""
import argparse
import os
from pathlib import Path

import numpy as np

from gamewm.train import edm96_train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="run output dir (samples/ is written under it)")
    ap.add_argument("--step", type=int, default=0)
    ap.add_argument("--horizon", type=int, default=48)
    ap.add_argument("--contexts", type=int, default=2)
    args = ap.parse_args()
    root = Path(os.environ.get("GAMEWM_ROOT", Path.cwd())) / "data" / "supertux_l1_96_16"
    cfg = edm96_train.TrainConfig(media_horizon=args.horizon, media_contexts=args.contexts)
    smp = Path(args.out) / "samples"
    smp.mkdir(parents=True, exist_ok=True)
    for split, prefix in (("test", "gt"), ("train", "train_gt")):
        for i, sel in enumerate(
                edm96_train.choose_media_contexts(cfg, root, args.horizon, split=split)):
            fr = np.load(root / "shards" / split / (sel["name"] + ".npy"))
            s0 = int(sel["s0"])
            frames = [np.asarray(fr[s0 + 4 + j]) for j in range(args.horizon)]
            fn = "%s_%07d_ctx%d_3s.mp4" % (prefix, args.step, i)
            edm96_train._write_video(frames, smp / fn)
            print("wrote", fn, sel["name"], "s0", s0, "frames", args.horizon)


if __name__ == "__main__":
    main()
