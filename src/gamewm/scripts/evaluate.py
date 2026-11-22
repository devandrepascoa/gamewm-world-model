"""Evaluate a checkpoint on held-out windows: PSNR/SSIM/MSE vs baselines,
worker-conditioned, plus action-sensitivity (GT vs shuffled vs zero actions).

    python -m gamewm.scripts.evaluate --ckpt data/ckpt/x/ema.pt --split both
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from gamewm.data.dataset import load_clip
from gamewm.diffusion.flow import sample_chunk
from gamewm.eval.metrics import lpips as lpips_fn
from gamewm.eval.metrics import ssim
from gamewm.train.loop import build_model

# Horizons are frames after the last observed context frame, using one sampled
# chunk per T frames: h=1..T comes from the first sampled chunk, h=T+1..2T from
# the second chunk conditioned on the first chunk's predictions (free-running).
HORIZONS = [1, 2, 4, 8]


def to_t(x, dev):
    return torch.from_numpy(x).permute(3, 0, 1, 2).float().unsqueeze(0).to(dev) / 127.5 - 1.0


def psnr(a, b):
    mse = ((a - b) ** 2).mean().item()
    return 10.0 * np.log10(4.0 / max(mse, 1e-3))


def collect_windows(files, valid_dir, actions_dir, C, chunks, per_run):
    T = 4
    need = C + chunks * T
    windows = []
    for f in files:
        name = Path(f).name
        clip = load_clip(f)
        if len(clip) < need:
            continue
        ap = Path(actions_dir) / Path(f).parent.name / name
        if not ap.exists():
            continue
        actions = np.load(ap)
        vp = None
        for cand in (Path(valid_dir) / Path(f).parent.name / name,
                     Path(valid_dir) / name):
            if cand.exists():
                vp = cand
                break
        if vp is None:
            raise FileNotFoundError(f"missing validity mask for {name} under {valid_dir}")
        valid = np.load(vp)
        if len(valid) != len(clip):
            raise ValueError(f"mask length {len(valid)} != clip {len(clip)} for {name}")
        starts = []
        for s in range(0, len(clip) - need + 1):
            if valid[s:s + need].all():
                starts.append(s)
        if not starts:
            continue
        idx = np.linspace(0, len(starts) - 1, min(per_run, len(starts))).astype(int)
        for j in idx:
            windows.append((f, int(starts[j]), clip, actions))
    return windows


@torch.no_grad()
def predict(model, ctx, act_chunk, steps):
    return sample_chunk(model, ctx, steps=steps, actions=act_chunk)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="data/ckpt/l1_act2_pilot/ema.pt")
    ap.add_argument("--split", default="both", choices=["val", "test", "both"])
    ap.add_argument("--limit-runs", type=int, default=40)
    ap.add_argument("--per-run", type=int, default=2)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--chunks", type=int, default=2)
    ap.add_argument("--out", default="reports/eval_metrics")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    obj = cfg.get("train", {}).get("objective", "velocity")
    if obj != "x0":
        print(f"WARNING: checkpoint objective={obj!r}; sampler is x0-parameterized")
    model = build_model(cfg).to(dev)
    model.load_state_dict(ck.get("ema") or ck["model"])
    model.eval()
    C = cfg["data"]["context"]
    shards = Path(cfg["data"]["shards"])
    valid_root = Path(cfg["data"]["valid"])
    actions_root = Path(cfg["data"]["actions"])
    T = cfg["data"]["target"]

    results = {}
    for split in (["val", "test"] if args.split == "both" else [args.split]):
        if split == "val":
            files = sorted((shards / "train").glob("*.npy"))[: args.limit_runs]
            vdir = valid_root / "val"
        else:
            files = sorted((shards / "test").glob("*.npy"))[: args.limit_runs]
            vdir = valid_root / "test"
        wins = collect_windows(files, vdir, actions_root, C, args.chunks, args.per_run)
        print(f"{split}: {len(wins)} windows")
        rows = []
        for f, s, clip, actions in wins:
            ctx = to_t(clip[s:s + C], dev)
            from gamewm.diffusion.flow import target_actions as _ta
            a0 = torch.from_numpy(
                _ta(actions[s:s + C + T], C, T).astype(np.int64)).to(dev)[None]
            a1 = torch.from_numpy(
                _ta(actions[s + T:s + C + 2 * T], C, T).astype(np.int64)).to(dev)[None]
            p1 = predict(model, ctx, a0, args.steps)
            ctx2 = torch.cat([ctx[:, :, T:], p1], dim=2)
            p2 = predict(model, ctx2, a1, args.steps)
            g1 = to_t(clip[s + C:s + C + T], dev)
            g2 = to_t(clip[s + C + T:s + C + 2 * T], dev)
            last = ctx[:, :, -1:]
            # action sensitivity at h=4 (one chunk)
            perm = torch.randperm(a0.shape[1], device=dev)
            ps = predict(model, ctx, a0[:, perm], args.steps)
            pz = predict(model, ctx, torch.zeros_like(a0), args.steps)
            for h in HORIZONS:
                # frame index h-1 after the context; second chunk starts at T
                p = p1[:, :, h - 1] if h <= T else p2[:, :, h - T - 1]
                g = g1[:, :, h - 1] if h <= T else g2[:, :, h - T - 1]
                rows.append({
                    "run": Path(f).stem, "h": h,
                    "model_mse": ((p - g) ** 2).mean().item(),
                    "model_psnr": psnr(p, g),
                    "model_ssim": ssim(p, g),
                    "repeat_mse": ((last - g) ** 2).mean().item(),
                    "repeat_psnr": psnr(last, g),
                    "shuffle_psnr": psnr(ps[:, :, h - 1], g) if h <= T else float("nan"),
                    "zero_psnr": psnr(pz[:, :, h - 1], g) if h <= T else float("nan"),
                })
        results[split] = rows

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Evaluation", ""]
    for split, rows in results.items():
        lines.append(f"## {split}")
        lines.append("| h | model PSNR | repeat PSNR | model SSIM | model MSE | shuffled PSNR | zero PSNR |")
        lines.append("|---|---|---|---|---|---|---|")
        for h in HORIZONS:
            rr = [r for r in rows if r["h"] == h]
            if not rr:
                continue
            mean = lambda k: float(np.mean([r[k] for r in rr]))
            lines.append(f"| {h} | {mean('model_psnr'):.2f} | {mean('repeat_psnr'):.2f} | "
                         f"{mean('model_ssim'):.3f} | {mean('model_mse'):.1f} | "
                         f"{mean('shuffle_psnr'):.2f} | {mean('zero_psnr'):.2f} |")
        lines.append("")
    text = "\n".join(lines) + "\n"
    (out.with_suffix(".md")).write_text(text)
    json.dump({s: {k: [r[k] for r in rows] for k in ("h", "model_psnr")} for s, rows in results.items()},
              open(out.with_suffix(".json"), "w"))
    print(text)


if __name__ == "__main__":
    main()
