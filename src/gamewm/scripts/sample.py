"""Generate a rollout from a seed clip and write an mp4.

    python -m gamewm.scripts.sample --ckpt data/ckpt/l1_clean60k/final.pt --chunks 30
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from gamewm.data.dataset import load_clip
from gamewm.diffusion.flow import rollout
from gamewm.train.loop import build_model
from gamewm.platform import describe, get_device, require_accelerator


def to_uint8(x):
    """(C, T, H, W) in [-1, 1] -> (T, H, W, C) uint8."""
    x = ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
    return x.permute(1, 2, 3, 0).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="data/ckpt/l1_clean60k/final.pt")
    ap.add_argument("--clip", default=None, help="path to a .npy shard to seed the rollout")
    ap.add_argument("--chunks", type=int, default=30)
    ap.add_argument("--steps", type=int, default=15)
    ap.add_argument("--scale", type=int, default=8)
    ap.add_argument("--out", default="samples/rollout.mp4")
    args = ap.parse_args()

    dev = require_accelerator("sample")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = build_model(cfg).to(dev)
    model.load_state_dict(ck.get("ema") or ck["model"])
    model.eval()

    if args.clip is None:
        root = Path(cfg["data"]["shards"])
        files = sorted(root.glob("test/*.npy")) or sorted(root.glob("*.npy"))
        if not files:
            raise SystemExit(f"no shards under {root}")
        args.clip = str(files[0])

    clip = load_clip(args.clip)
    ctx = torch.from_numpy(clip[: cfg["data"]["context"]])
    ctx = (ctx.permute(3, 0, 1, 2).float().unsqueeze(0) / 127.5 - 1.0).to(dev)

    out = rollout(model, ctx, chunks=args.chunks, steps=args.steps)
    frames = to_uint8(out[0])
    h, w = frames.shape[1:3]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        args.out,
        cv2.VideoWriter_fourcc(*"mp4v"),
        20,
        (w * args.scale, h * args.scale),
    )
    for fr in frames:
        big = cv2.resize(fr, (w * args.scale, h * args.scale), interpolation=cv2.INTER_NEAREST)
        writer.write(cv2.cvtColor(big, cv2.COLOR_RGB2BGR))
    writer.release()
    print(f"wrote {args.out} ({frames.shape[0]} frames, {frames.shape[1]}x{frames.shape[2]} -> x{args.scale})")


if __name__ == "__main__":
    main()
