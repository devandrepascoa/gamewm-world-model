"""Generate an action-conditioned rollout for a clip and write a comparison video.

    python -m gamewm.scripts.rollout --ckpt data/ckpt/x/ema.pt \
        --clip data/supertux_l1_48/shards/test/<run>.npy --chunks 4 --steps 8 \
        --mode gt --out out/rollout.mp4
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


def to_t(x, dev):
    return torch.from_numpy(x).permute(3, 0, 1, 2).float().unsqueeze(0).to(dev) / 127.5 - 1.0


def to_u8(x):
    x = ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
    return x.permute(1, 2, 3, 0).cpu().numpy()


def side_by_side(gt, pred, ctx_len, scale):
    """gt/pred: (T,H,W,3) uint8. Return (T, 2H+gap, W, 3)."""
    T = max(len(gt), len(pred))
    out = np.full((T, gt.shape[1] * 2 + 8, gt.shape[2], 3), 255, np.uint8)
    out[:len(gt), :gt.shape[1]] = gt
    out[:len(pred), gt.shape[1] + 8:] = pred
    out = np.repeat(np.repeat(out, scale, axis=1), scale, axis=2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="data/ckpt/l1_act2_pilot/ema.pt")
    ap.add_argument("--clip", required=True)
    ap.add_argument("--actions", default=None)
    ap.add_argument("--start", type=int, default=None)
    ap.add_argument("--chunks", type=int, default=4)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--scale", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", default="gt",
                    choices=["gt", "shuffled", "zero", "left", "right", "jump"])
    ap.add_argument("--out", default="out/rollout.mp4")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = require_accelerator("rollout")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = build_model(cfg).to(dev)
    model.load_state_dict(ck.get("ema") or ck["model"])
    model.eval()

    C, T = cfg["data"]["context"], cfg["data"]["target"]
    clip = load_clip(args.clip)
    apath = args.actions
    if apath is None:
        p = Path(args.clip)
        split = p.parent.name
        apath = str(Path(cfg["data"]["actions"]) / split / p.name)
    actions = np.load(apath)
    need = C + args.chunks * T
    if len(clip) < need:
        raise SystemExit(f"clip too short: {len(clip)} < {need}")
    start = args.start if args.start is not None else 0
    start = max(0, min(start, len(clip) - need))

    ctx = to_t(clip[start:start + C], dev)
    from gamewm.diffusion.flow import target_actions
    act = torch.from_numpy(target_actions(
        actions[start:start + need], C, args.chunks * T).astype(np.int64)).to(dev)[None]
    if args.mode == "shuffled":
        perm = torch.randperm(act.shape[1], device=dev)
        act = act[:, perm]
    elif args.mode == "zero":
        act = torch.zeros_like(act)
    elif args.mode == "left":
        act = torch.full_like(act, 1)
    elif args.mode == "right":
        act = torch.full_like(act, 2)
    elif args.mode == "jump":
        act = torch.full_like(act, 4)

    with torch.no_grad():
        frames = rollout(model, ctx, chunks=args.chunks, steps=args.steps, actions=act)
    pred = to_u8(frames[0])
    gt = clip[start:start + frames.shape[2]]
    ctx_part = clip[start + frames.shape[2]:] if False else None

    vis = side_by_side(gt, pred, C, args.scale)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    h, w = vis.shape[1:3]
    writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))
    for fr in vis:
        writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    writer.release()
    sheet = Path(args.out).with_suffix(".png")
    grid = np.concatenate([vis[i] for i in range(0, min(len(vis), 24), 4)], axis=1)
    cv2.imwrite(str(sheet), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    print(f"wrote {args.out} ({vis.shape[0]} frames) and {sheet}")


if __name__ == "__main__":
    main()
