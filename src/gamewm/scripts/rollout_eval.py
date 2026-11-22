"""Long-horizon rollout evaluation (codex-reviewed design).

Seed = the real initial C context frames.  All future frames are generated
autoregressively from the ground-truth action stream (no resets, no future
frames); after chunk one the context contains the model's own predictions.

Branches:
  free  : context = generated frames (deployed behaviour)
  reset : context = ground-truth frames at each chunk (same chunk noise as free)

Reported:
  - per-horizon MSE/PSNR of free running vs seed-anchored repeat-last
  - reset branch MSE (teacher-forced context) and free-reset drift ratio
  - motion-region MSE (pixels whose GT changed vs previous GT frame)
  - per-run bootstrap 95% CIs and the frozen go/no-go gates
  - boundary-marked preview video (16-frame GT seed | generated frames)

    python -m gamewm.scripts.rollout_eval --ckpt data/ckpt/l1_x0_pilot2/best.pt \
        --split val --chunks 5 --out reports/rollout_val_5.json \
        --preview reports/rollout_preview.mp4
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from gamewm.data.dataset import WindowDataset
from gamewm.diffusion.flow import action_bits, sample_chunk, target_actions
from gamewm.train.loop import build_model

ROOT = Path(__file__).resolve().parents[3]


def load_cfg(ck):
    cfg = ck["cfg"]
    cfg = {k: dict(v) if isinstance(v, dict) else v for k, v in cfg.items()}
    return cfg


def find_clips(ds, need, per_run=1, max_runs=None):
    """Run-balanced contiguous valid starts, frozen deterministically."""
    clips = []
    for i, f in enumerate(ds.files):
        valid = None
        if ds.valid_root is not None:
            vp = ds.valid_root / f.name
            if not vp.exists():
                continue
            valid = np.load(vp, mmap_mode="r")
        clip = np.load(f, mmap_mode="r")
        if len(clip) < need:
            continue
        starts = list(range(0, len(clip) - need + 1))
        if valid is not None:
            if len(valid) < len(clip):
                continue
            starts = [s for s in starts if valid[s:s + need].all()]
        if not starts:
            continue
        # deterministic even spread of per-run starts, middle of each segment
        take = min(per_run, len(starts))
        idx = [int(round((j + 1) * len(starts) / (take + 1))) for j in range(take)]
        for j in idx:
            clips.append({"file": str(f), "run": f.stem, "start": int(starts[j]),
                          "length": int(len(clip))})
        if max_runs is not None and len(clips) >= max_runs:
            break
    return clips


def pick_clips(args, ds, need):
    cf = Path(args.clips_file) if args.clips_file else None
    if cf is not None and cf.exists() and not args.regen_clips:
        return json.loads(cf.read_text())["clips"]
    clips = find_clips(ds, need, per_run=args.per_run, max_runs=args.limit)
    if not clips:
        sys.exit("no clips with a long enough valid span")
    if cf is not None:
        cf.parent.mkdir(parents=True, exist_ok=True)
        cf.write_text(json.dumps({"need": need, "clips": clips}, indent=1))
    return clips


def make_noise(b, T, h, w, dev, seed):
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randn(b, 3, T, h, w, generator=g).to(dev)


def run_rollouts(model, clip, act, C, T, chunks, dev, steps, seed):
    """Return (free_frames, reset_frames) tensors (chunks*T, 3, H, W)."""
    gt_np = np.ascontiguousarray(clip[C:C + chunks * T])  # (N*T,H,W,3) uint8
    gt = torch.from_numpy(gt_np).permute(0, 3, 1, 2)      # (N*T,3,H,W)
    seed_frames = np.ascontiguousarray(clip[:C])
    acts = torch.from_numpy(np.ascontiguousarray(
        target_actions(act[None], C, chunks * T)[0])).to(dev)  # (N*T,) long
    h, w = gt_np.shape[1:3]
    eps = make_noise(1, T, h, w, dev, seed)
    free_ctx = torch.from_numpy(seed_frames[None]).float().to(dev) / 127.5 - 1
    free_ctx = free_ctx.permute(0, 4, 1, 2, 3)
    reset_ctx = free_ctx.clone()
    free, reset = [], []
    for k in range(chunks):
        a = acts[k * T:(k + 1) * T][None]
        e = eps  # same initial noise for both branches
        p_free = sample_chunk(model, free_ctx, steps=steps, actions=a, eps=e)
        if k == 0:
            reset_ctx = free_ctx.clone()
        else:
            # GT context: the C ground-truth frames ending at this chunk
            rc = np.ascontiguousarray(clip[C + k * T - C:C + k * T][None])
            reset_ctx = torch.from_numpy(rc).float().to(dev).permute(0, 4, 1, 2, 3) / 127.5 - 1
        p_reset = sample_chunk(model, reset_ctx, steps=steps, actions=a, eps=e)
        if k == 0:
            assert torch.allclose(p_free, p_reset, atol=1e-3, rtol=1e-3), \
                "first chunk must be identical for both branches"
        free.append(p_free[0].float().cpu().permute(1, 0, 2, 3))
        reset.append(p_reset[0].float().cpu().permute(1, 0, 2, 3))
        # slide the free context with generated frames
        new = p_free.detach().to(free_ctx.dtype)
        free_ctx = torch.cat([free_ctx[:, :, new.shape[2]:], new], dim=2)
    return torch.cat(free, 0), torch.cat(reset, 0), gt


def metrics_for(free, reset, gt, seed_last):
    gt_f = gt.float() / 127.5 - 1.0
    rep = seed_last.float()[None].repeat(gt_f.shape[0], 1, 1, 1) / 127.5 - 1.0
    prev = torch.cat([seed_last.float()[None], gt_f[:-1]], 0)
    motion = (gt_f - prev).abs().mean(1) > (2.0 / 127.5)
    n = gt_f.shape[0]
    out = {"h": {}, "free": float(F.mse_loss(free, gt_f).item()),
           "reset": float(F.mse_loss(reset, gt_f).item()),
           "repeat": float(F.mse_loss(rep, gt_f).item())}
    for h in range(1, n + 1):
        e_free = (free[h - 1] - gt_f[h - 1]) ** 2
        e_rep = (rep[h - 1] - gt_f[h - 1]) ** 2
        e_res = (reset[h - 1] - gt_f[h - 1]) ** 2
        m = motion[h - 1]
        out["h"][str(h)] = {
            "free": float(e_free.mean().item()),
            "repeat": float(e_rep.mean().item()),
            "reset": float(e_res.mean().item()),
            "free_motion": float(e_free.mean(0)[m].mean().item()) if int(m.sum()) else None,
            "repeat_motion": float(e_rep.mean(0)[m].mean().item()) if int(m.sum()) else None,
        }
    return out


def bootstrap(values, n=1000, seed=0):
    a = np.asarray(values, dtype=np.float64)
    if len(a) == 0:
        return [float("nan")] * 2
    rng = np.random.default_rng(seed)
    means = [rng.choice(a, size=len(a), replace=True).mean() for _ in range(n)]
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def write_preview(clip, free, pred_frames, out, T):
    """Boundary-marked preview: seed | generated; GT top row, prediction bottom."""
    import cv2
    seed = np.ascontiguousarray(clip[:16])
    gt = clip[16:16 + free.shape[0]]
    gap = np.full((36, 3, 3), 30, np.uint8)
    def strip(imgs):
        parts = []
        for i, im in enumerate(imgs):
            if i:
                parts.append(gap)
            parts.append(im)
        return np.concatenate(parts, axis=1)
    gt_u8 = np.ascontiguousarray(gt.astype(np.uint8))
    pred_u8 = ((free.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()
    seed_u8 = np.ascontiguousarray(seed.astype(np.uint8))
    # clip arrays are HWC; strip needs HWC lists
    left = strip(list(seed_u8))
    gtr = strip(list(gt_u8))
    predr = strip(list(pred_u8))
    sep = np.full((36, 3, 3), 200, np.uint8)
    bsep = np.full((36, 3, 3), 220, np.uint8)
    top = np.concatenate([left, bsep, gtr], axis=1)
    bot = np.concatenate([left, bsep, predr], axis=1)
    rowgap = np.full((3, top.shape[1], 3), 30, np.uint8)
    canvas = np.concatenate([top, rowgap, bot], axis=0)
    # keep even dimensions for yuv420p
    if canvas.shape[1] % 2:
        canvas = np.pad(canvas, ((0, 0), (0, 1), (0, 0)), mode="edge")
    if canvas.shape[0] % 2:
        canvas = np.pad(canvas, ((0, 1), (0, 0), (0, 0)), mode="edge")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out.with_suffix(".png")), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    path = out.with_suffix(".mp4")
    scale = 5
    h, w = canvas.shape[:2]
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{w * scale}x{h * scale}", "-r", "20", "-i", "-",
         "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
        stdin=subprocess.PIPE)
    big = np.repeat(np.repeat(canvas, scale, axis=0), scale, axis=1)
    for _ in range(3):
        ff.stdin.write(big.tobytes())
    ff.stdin.close()
    ff.wait()
    return str(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="data/ckpt/l1_x0_pilot2/best.pt")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--chunks", type=int, default=5)
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="max clips")
    ap.add_argument("--per-run", type=int, default=1)
    ap.add_argument("--clips-file", default=None)
    ap.add_argument("--regen-clips", action="store_true")
    ap.add_argument("--out", default="reports/rollout_eval.json")
    ap.add_argument("--preview", default=None)
    ap.add_argument("--clip-seed", type=int, default=0)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = load_cfg(ck)
    if cfg.get("train", {}).get("objective", "x0") != "x0":
        sys.exit("checkpoint is not x0-parameterized")
    model = build_model(cfg).to(dev)
    model.load_state_dict(ck.get("ema") or ck["model"])
    model.eval()
    C, T = cfg["data"]["context"], cfg["data"]["target"]
    root = ROOT / "data" / "supertux_l1_48"
    split_dir = "train" if args.split == "val" else "test"
    ds = WindowDataset(str(root / "shards"), context=C, target=T,
                       files_split=split_dir, valid_root=str(root / "valid"),
                       valid_split=args.split, actions_root=str(root / "actions"),
                       use_event_weights=False, use_dedup=False)
    need = C + args.chunks * T
    clips = pick_clips(args, ds, need)
    print(f"{len(clips)} clips, need {need} frames, {args.chunks} chunks")

    per_run = []
    preview_done = False
    with torch.no_grad():
        for n, c in enumerate(clips):
            clip = np.load(c["file"], mmap_mode="r")[c["start"]:c["start"] + need]
            act = np.load(Path(c["file"]).parent.parent.parent / "actions" / ds.files_split
                          / Path(c["file"]).name)
            act = act[c["start"]:c["start"] + need]
            free, reset, gt = run_rollouts(model, clip, act, C, T, args.chunks, dev,
                                           args.steps, args.clip_seed + n)
            seed_last = torch.from_numpy(
                np.ascontiguousarray(clip[C - 1])).float().permute(2, 0, 1)
            m = metrics_for(free, reset, gt, seed_last)
            m["run"] = c["run"]
            m["start"] = c["start"]
            per_run.append(m)
            print(f"[{n + 1}/{len(clips)}] {c['run']} start={c['start']} "
                  f"free={m['free']:.4f} reset={m['reset']:.4f} repeat={m['repeat']:.4f}")
            if args.preview and not preview_done:
                pred = free
                write_preview(clip, pred, pred, args.preview, T)
                preview_done = True

    # aggregate + CIs
    n = args.chunks * T
    agg = {"h": {}}
    for h in range(1, n + 1):
        key = str(h)
        free = [r["h"][key]["free"] for r in per_run]
        reset = [r["h"][key]["reset"] for r in per_run]
        rep = [r["h"][key]["repeat"] for r in per_run]
        gain = np.asarray(rep) - np.asarray(free)  # positive = beats repeat
        ratio = np.asarray(free) / np.maximum(np.asarray(reset), 1e-9)
        agg["h"][key] = {
            "free": float(np.mean(free)), "reset": float(np.mean(reset)),
            "repeat": float(np.mean(rep)),
            "gain_vs_repeat": float(np.mean(gain)),
            "gain_ci": bootstrap(gain.tolist(), seed=h),
            "free_over_reset": float(np.mean(ratio)),
        }
    # frozen gates (codex)
    low = [agg["h"][str(h)]["gain_ci"][0] for h in range(4, min(20, n) + 1)]
    low40 = [agg["h"][str(h)]["gain_ci"][0] for h in range(40, n + 1) if h <= n]
    drift = [agg["h"][str(h)]["free_over_reset"] for h in range(40, n + 1)] if n >= 40 else []
    gates = {
        "prediction_h4_h20": bool(len(low) and min(low) > 0),
        "prediction_h40_h60": bool(len(low40) and min(low40) > 0),
        "drift_h40_h60_le_1.5": bool(len(drift) and max(drift) <= 1.5),
        "note": "control gate needs same-state engine branches; not measured here",
    }
    gates["pass"] = gates["prediction_h4_h20"] and (
        gates["prediction_h40_h60"] if n >= 40 else True) and (
        gates["drift_h40_h60_le_1.5"] if n >= 40 else True)
    result = {"ckpt": args.ckpt, "split": args.split, "chunks": args.chunks,
              "steps": args.steps, "clips": len(clips), "seed": args.clip_seed,
              "per_run": per_run, "agg": agg, "gates": gates}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(f"\nwrote {out}")
    for h in (4, 8, 12, 16, 20, 40, 60):
        if h <= n:
            a = agg["h"][str(h)]
            print(f"h{h:3d}: free {a['free']:.4f}  repeat {a['repeat']:.4f}  "
                  f"reset {a['reset']:.4f}  gain {a['gain_vs_repeat']:+.4f} "
                  f"CI {a['gain_ci'][0]:+.4f}  free/reset {a['free_over_reset']:.2f}")
    print("gates:", json.dumps(gates))


if __name__ == "__main__":
    main()
