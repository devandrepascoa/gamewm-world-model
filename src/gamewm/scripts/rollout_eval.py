"""Long-horizon rollout evaluation (codex-reviewed design).

Seed = the real initial C context frames.  All future frames are generated
autoregressively from the ground-truth action stream (no resets, no future
frames); after chunk one the context contains the model's own predictions.

Branches (same deterministic per-chunk noise):
  free  : context = generated frames (deployed behaviour)
  reset : context = the last C ground-truth frames before each chunk

Reported:
  - per-horizon MSE/PSNR of free-running vs seed-anchored repeat-last
  - reset-branch MSE and pooled free/reset drift ratio over h40-h60
  - motion-region MSE (GT-frame-diff mask) with mask coverage
  - one paired bootstrap CI per horizon band (runs resampled, clips grouped)
  - frozen gates; overall pass only when every gate is evaluated and passes
  - boundary-marked progressive preview video (seed | generated reveal)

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
from gamewm.platform import describe, get_device, require_accelerator

ROOT = Path(__file__).resolve().parents[3]
PX = 3 * 36 * 48  # pixels per generated frame


def load_cfg(ck):
    return {k: dict(v) if isinstance(v, dict) else v for k, v in ck["cfg"].items()}


def valid_starts(ds, f, need):
    vp = None
    if ds.valid_root is not None:
        vp = ds.valid_root / f.name
        if not vp.exists():
            return None
    clip_len = int(np.load(f, mmap_mode="r").shape[0])
    if clip_len < need:
        return None
    starts = np.arange(0, clip_len - need + 1)
    if vp is not None:
        valid = np.load(vp, mmap_mode="r")
        if len(valid) < clip_len:
            return None
        ok = np.array([bool(valid[s:s + need].all()) for s in starts], dtype=bool) \
            if len(starts) <= 4000 else np.array([bool(valid[s:s + need].all())
                                                  for s in starts], dtype=bool)
        starts = starts[ok]
    return starts


def action_ok(ds, f, start, need):
    """Shifted target-action slice needs exactly start + need - 1 rows."""
    ap = ds.actions_root / f.name if ds.actions_root else None
    if ap is None or not ap.exists():
        return False
    act_len = int(np.load(ap, mmap_mode="r").shape[0])
    return act_len >= start + need - 1


def find_clips(ds, need, per_run=1, max_runs=None):
    clips = []
    for f in ds.files:
        starts = valid_starts(ds, f, need)
        if starts is None or not len(starts):
            continue
        starts = np.array([s for s in starts if action_ok(ds, f, int(s), need)],
                          dtype=np.int64)
        if not len(starts):
            continue
        take = min(per_run, len(starts))
        # distinct, evenly spread POSITIONS into the starts array
        if take <= 1:
            pos = [len(starts) // 2]
        else:
            pos = sorted(set(int(round(v)) for v in
                             np.linspace(0, len(starts) - 1, take)))
            while len(pos) < take:
                for p in range(len(starts)):
                    if p not in pos:
                        pos.append(p)
                        break
                pos = sorted(pos)
            pos = pos[:take]
        for p in pos:
            clips.append({"file": str(f), "run": f.stem, "start": int(starts[p])})
            if max_runs is not None and len(clips) >= max_runs:
                break
        if max_runs is not None and len(clips) >= max_runs:
            break
    return clips


def validate_clips(clips, ds, need, split):
    ok = []
    seen = set()
    by_name = {p.name: p for p in ds.files}
    for c in clips:
        f = resolve_clip(c["file"])
        # rebase an absolute foreign path onto the local split file of the same name
        if f.name in by_name:
            f = by_name[f.name]
        elif f not in ds.files:
            continue
        key = (str(f), int(c["start"]))
        if key in seen:
            continue
        seen.add(key)
        start = int(c["start"])
        starts = valid_starts(ds, f, need)
        if starts is None or start not in set(int(s) for s in starts):
            continue
        if not action_ok(ds, f, start, need):
            continue
        c2 = dict(c)
        c2["file"] = str(f)
        ok.append(c2)
    return ok


def pick_clips(args, ds, need):
    cf = Path(args.clips_file) if args.clips_file else None
    if cf is not None and cf.exists() and not args.regen_clips:
        data = json.loads(cf.read_text())
        if int(data.get("need", -1)) != need:
            sys.exit(f"clips file need={data.get('need')} != {need}; use --regen-clips")
        if data.get("split") not in (None, args.split):
            sys.exit(f"clips file split={data.get('split')} != {args.split}")
        uniq = {(str(Path(c["file"])), int(c["start"])) for c in data["clips"]}
        clips = validate_clips(data["clips"], ds, need, args.split)
        if len(clips) != len(uniq):
            sys.exit(f"clips file invalid for split={args.split}: "
                     f"{len(uniq) - len(clips)} clips failed validation")
        return clips
    clips = find_clips(ds, need, per_run=args.per_run, max_runs=args.limit)
    if not clips:
        sys.exit("no clips with a long enough valid span")
    if cf is not None:
        cf.parent.mkdir(parents=True, exist_ok=True)
        cf.write_text(json.dumps({"need": need, "split": args.split,
                                  "clips": clips}, indent=1))
    return clips


def make_noise(T, h, w, dev, seed):
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randn(1, 3, T, h, w, generator=g).to(dev)


def run_rollouts(model, clip, act, C, T, chunks, dev, steps, seed):
    """Return (free, reset, gt) as (chunks*T,3,H,W) tensors."""
    gt_np = np.ascontiguousarray(clip[C:C + chunks * T])
    gt = torch.from_numpy(gt_np.copy()).permute(0, 3, 1, 2)
    seed_np = np.ascontiguousarray(clip[:C])
    acts = torch.from_numpy(np.ascontiguousarray(
        target_actions(act[None], C, chunks * T)[0])).to(dev)
    h, w = gt_np.shape[1:3]
    free_ctx = torch.from_numpy(seed_np[None].copy()).float().to(dev) / 127.5 - 1
    free_ctx = free_ctx.permute(0, 4, 1, 2, 3)
    free, reset = [], []
    for k in range(chunks):
        a = acts[k * T:(k + 1) * T][None]
        e = make_noise(T, h, w, dev, seed * 1000 + k)  # fresh noise per chunk
        p_free = sample_chunk(model, free_ctx, steps=steps, actions=a, eps=e)
        if k == 0:
            reset_ctx = free_ctx.clone()
        else:
            rc = np.ascontiguousarray(clip[C + k * T - C:C + k * T][None])
            reset_ctx = torch.from_numpy(rc.copy()).float().to(dev) / 127.5 - 1
            reset_ctx = reset_ctx.permute(0, 4, 1, 2, 3)
        p_reset = sample_chunk(model, reset_ctx, steps=steps, actions=a, eps=e)
        if k == 0:
            assert torch.allclose(p_free, p_reset, atol=1e-3, rtol=1e-3), \
                "first chunk must be identical for both branches"
        free.append(p_free[0].float().cpu().permute(1, 0, 2, 3))
        reset.append(p_reset[0].float().cpu().permute(1, 0, 2, 3))
        new = p_free.detach().to(free_ctx.dtype)
        free_ctx = torch.cat([free_ctx[:, :, new.shape[2]:], new], dim=2)
    return torch.cat(free, 0), torch.cat(reset, 0), gt


def metrics_for(free, reset, gt, seed_last):
    gt_f = gt.float() / 127.5 - 1.0
    sf = seed_last.float() / 127.5 - 1.0              # normalized seed frame
    n = gt_f.shape[0]
    rep = sf[None].repeat(n, 1, 1, 1)
    prev = torch.cat([sf[None], gt_f[:-1]], 0)
    motion = (gt_f - prev).abs().mean(1) > (2.0 / 127.5)
    out = {"h": {}}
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
            "motion_frac": float(m.float().mean().item()),
        }
    return out


def bootstrap_ci(vals, n=1000, seed=0):
    a = np.asarray(vals, dtype=np.float64)
    if len(a) == 0:
        return [float("nan")] * 2
    if len(a) == 1:
        return [float(a[0]), float(a[0])]
    rng = np.random.default_rng(seed)
    means = [rng.choice(a, size=len(a), replace=True).mean() for _ in range(n)]
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def psnr(mse):
    return float(10.0 * np.log10(4.0 / max(mse, 1e-6)))


def aggregate(per_run, chunks, T):
    n = chunks * T
    # group clips by run so bootstrap resamples runs, not clips
    runs = {}
    for r in per_run:
        runs.setdefault(r["run"], []).append(r["h"])

    def run_band_gain(hs):
        out = {}
        for run, hs_list in runs.items():
            g = []
            for hh in hs_list:
                for h in hs:
                    g.append(hh[str(h)]["repeat"] - hh[str(h)]["free"])
            out[run] = float(np.mean(g))
        return out

    # a gate needs its *complete* band: h4..h20 and h40..h60
    band1 = list(range(4, 21)) if n >= 20 else []
    band2 = list(range(40, 61)) if n >= 60 else []
    band3 = list(range(80, 101)) if n >= 100 else []  # late 5 s (chunks=25)
    agg = {"h": {}, "bands": {}}
    for h in range(1, n + 1):
        f = [r["h"][str(h)]["free"] for r in per_run]
        rs = [r["h"][str(h)]["reset"] for r in per_run]
        rp = [r["h"][str(h)]["repeat"] for r in per_run]
        agg["h"][str(h)] = {"free": float(np.mean(f)), "reset": float(np.mean(rs)),
                            "repeat": float(np.mean(rp))}
    for name, band in (("h4_h20", band1), ("h40_h60", band2), ("h80_h100", band3)):
        if not band:
            continue
        gains = run_band_gain(band)
        agg["bands"][name] = {
            "evaluated": True, "horizons": band,
            "mean_gain": float(np.mean(list(gains.values()))),
            "gain_ci": bootstrap_ci(list(gains.values()), seed=len(band)),
            "n_runs": len(gains),
        }
    # pooled drift: total free error / total reset error over h40-h60
    if band2:
        sf = sr = 0.0
        for r in per_run:
            for h in band2:
                sf += r["h"][str(h)]["free"] * PX
                sr += r["h"][str(h)]["reset"] * PX
        agg["bands"]["drift"] = {"evaluated": True, "horizons": band2,
                                 "free_over_reset": float(sf / max(sr, 1e-9)),
                                 "free_mse": float(sf / (len(per_run) * len(band2) * PX)),
                                 "reset_mse": float(sr / (len(per_run) * len(band2) * PX))}
    if band3:
        sf = sr = 0.0
        for r in per_run:
            for h in band3:
                sf += r["h"][str(h)]["free"] * PX
                sr += r["h"][str(h)]["reset"] * PX
        agg["bands"]["drift_5s"] = {"evaluated": True, "horizons": band3,
                                    "free_over_reset": float(sf / max(sr, 1e-9)),
                                    "free_mse": float(sf / (len(per_run) * len(band3) * PX)),
                                    "reset_mse": float(sr / (len(per_run) * len(band3) * PX))}
    # motion aggregates
    mot = [r["h"] for r in per_run]
    fracs = [hh[str(h)]["motion_frac"] for hh in mot for h in range(1, n + 1)]
    fms = [hh[str(h)]["free_motion"] for hh in mot for h in range(1, n + 1)
           if hh[str(h)]["free_motion"] is not None]
    rms = [hh[str(h)]["repeat_motion"] for hh in mot for h in range(1, n + 1)
           if hh[str(h)]["repeat_motion"] is not None]
    agg["motion"] = {"label": "mean per-frame motion MSE (non-empty masks averaged equally)",
                     "coverage": float(np.mean(fracs)) if fracs else 0.0,
                     "free_mse": float(np.mean(fms)) if fms else None,
                     "repeat_mse": float(np.mean(rms)) if rms else None}
    # frozen gates
    g = {}
    b1 = agg["bands"].get("h4_h20")
    b2 = agg["bands"].get("h40_h60")
    d = agg["bands"].get("drift")
    g["prediction_h4_h20"] = {"evaluated": b1 is not None,
                              "pass": bool(b1 and b1["gain_ci"][0] > 0)}
    g["prediction_h40_h60"] = {"evaluated": b2 is not None,
                               "pass": bool(b2 and b2["gain_ci"][0] > 0)}
    if band3:
        dl = agg["bands"].get("drift_5s")
        g["drift_h80_h100_le_1.5"] = {"evaluated": dl is not None,
                                      "pass": bool(dl is not None and dl["free_over_reset"] <= 1.5)}
    g["drift_h40_h60_le_1.5"] = {"evaluated": d is not None,
                                 "pass": bool(d and d["free_over_reset"] <= 1.5)}
    g["control"] = {"evaluated": False, "pass": False,
                    "note": "needs same-state engine branches; not measured here"}
    required = [g["prediction_h4_h20"], g["prediction_h40_h60"],
                g["drift_h40_h60_le_1.5"], g["control"]]
    if band3:
        required.append(g["drift_h80_h100_le_1.5"])
    g["all_evaluated"] = all(x["evaluated"] for x in required)
    g["pass"] = bool(g["all_evaluated"] and all(x["pass"] for x in required))
    agg["gates"] = g
    return agg


def strip_imgs(imgs, gap=3):
    parts = []
    for i, im in enumerate(imgs):
        if i:
            parts.append(np.full((im.shape[0], gap, 3), 30, np.uint8))
        parts.append(im)
    return np.concatenate(parts, axis=1)


def write_preview(clip, free, out, C):
    """PNG contact sheet + a real 3 s rollout video ([GT | prediction] frames)."""
    import cv2
    seed = np.ascontiguousarray(clip[:C])
    gt = np.ascontiguousarray(clip[C:C + free.shape[0]])
    pred = ((free.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8) \
        .permute(0, 2, 3, 1).numpy()
    n = pred.shape[0]
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # contact sheet: seed | generated timeline, GT above prediction
    bcol = np.full((gt.shape[1], 2, 3), 220, np.uint8)
    top = np.concatenate([strip_imgs(list(seed)), bcol, strip_imgs(list(gt))], axis=1)
    bot = np.concatenate([strip_imgs(list(seed)), bcol, strip_imgs(list(pred))], axis=1)
    sheet = np.concatenate([top, np.full((3, top.shape[1], 3), 30, np.uint8), bot], axis=0)
    cv2.imwrite(str(out.with_suffix(".png")), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))

    # real videos: prediction-only (what the model generates) + GT reference
    h, w = gt.shape[1:3]
    scale = 8
    def write_video(frames_np, path):
        fh, fw = frames_np[0].shape[:2]
        ff = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
             "-pix_fmt", "rgb24", "-s", f"{fw * scale}x{fh * scale}", "-r", "20",
             "-i", "-", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE)
        for fr in frames_np:
            big = np.repeat(np.repeat(fr, scale, axis=0), scale, axis=1)
            ff.stdin.write(big.tobytes())
        ff.stdin.close()
        rc = ff.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg preview failed with code {rc}")

    path = out.with_suffix(".mp4")
    write_video(list(pred), path)
    write_video(list(gt), out.with_name(out.stem + "_gt.mp4"))
    return str(path)


def resolve_clip(path):
    """Make frozen clip manifests portable across machines/homes."""
    p = Path(path)
    if p.exists():
        return p
    parts = p.parts
    if "data" in parts:
        i = len(parts) - 1 - parts[::-1].index("data")
        q = ROOT.joinpath(*parts[i:])
        if q.exists():
            return q
    for sub in ("shards/train", "shards/val", "shards/test"):
        q = ROOT / "data" / "supertux_l1_48" / sub / p.name
        if q.exists():
            return q
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="data/ckpt/l1_x0_pilot2/best.pt")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--chunks", type=int, default=5)
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--per-run", type=int, default=1)
    ap.add_argument("--clips-file", default=None)
    ap.add_argument("--regen-clips", action="store_true")
    ap.add_argument("--out", default="reports/rollout_eval.json")
    ap.add_argument("--preview", default=None)
    ap.add_argument("--clip-seed", type=int, default=0)
    args = ap.parse_args()
    if args.per_run < 1:
        sys.exit("--per-run must be >= 1")
    if args.limit is not None and args.limit < 1:
        sys.exit("--limit must be >= 1")

    dev = require_accelerator("rollout_eval")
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
    print(f"{len(clips)} clips | need {need} frames | chunks {args.chunks} | "
          f"split {args.split} | steps {args.steps}")

    per_run = []
    preview_done = False
    with torch.no_grad():
        for n, c in enumerate(clips):
            f = resolve_clip(c["file"])
            clip = np.load(f, mmap_mode="r")[c["start"]:c["start"] + need]
            act = np.load(ds.actions_root / f.name)[c["start"]:c["start"] + need]
            free, reset, gt = run_rollouts(model, clip, act, C, T, args.chunks,
                                           dev, args.steps, args.clip_seed + n)
            seed_last = torch.from_numpy(
                np.ascontiguousarray(clip[C - 1])).float().permute(2, 0, 1)
            m = metrics_for(free, reset, gt, seed_last)
            m["run"] = c["run"]
            m["start"] = c["start"]
            per_run.append(m)
            if args.preview and not preview_done:
                write_preview(clip, free, args.preview, C)
                preview_done = True
            print(f"[{n + 1}/{len(clips)}] {c['run']} start={c['start']} "
                  f"h4 free={m['h']['4']['free']:.4f} rep={m['h']['4']['repeat']:.4f}")

    agg = aggregate(per_run, args.chunks, T)
    result = {"ckpt": args.ckpt, "split": args.split, "chunks": args.chunks,
              "steps": args.steps, "clips": len(clips), "seed": args.clip_seed,
              "per_run": per_run, "agg": agg}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(f"\nwrote {out} (+.json)")
    n = args.chunks * T
    for h in (4, 8, 12, 16, 20, 40, 60):
        if h <= n:
            a = agg["h"][str(h)]
            print(f"h{h:3d}: free {a['free']:.4f} ({psnr(a['free']):.2f} dB) | "
                  f"repeat {a['repeat']:.4f} ({psnr(a['repeat']):.2f} dB) | "
                  f"reset {a['reset']:.4f}")
    print("bands:", json.dumps(agg["bands"], indent=1))
    print("gates:", json.dumps(agg["gates"], indent=1))


if __name__ == "__main__":
    main()
