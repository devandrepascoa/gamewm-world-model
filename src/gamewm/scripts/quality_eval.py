"""Rendering-quality + rollout-stability evaluation.

Reports, on frozen held-out clips:
  * h1..h4 PSNR/SSIM/LPIPS with clean GT context (single-step sampler)
  * sharpness: gradient-energy ratio pred/GT and edge L1 error, overall and on
    moving regions (GT frame-difference mask)
  * free-running 1 s / 3 s / 5 s MSE+PSNR vs repeat-last and vs a GT-reset branch

    python -m gamewm.scripts.quality_eval --ckpt data/ckpt/l1_sharp10/best.pt \
        --chunks 25 --limit 24 --out reports/quality_sharp10.json
"""

import argparse
import pathlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from gamewm.data.dataset import WindowDataset
from gamewm.diffusion.flow import sample_chunk, target_actions
from gamewm.eval.metrics import lpips as lpips_fn
from gamewm.eval.metrics import psnr, ssim
from gamewm.train.loop import build_model
from gamewm.platform import describe, get_device, require_accelerator

ROOT = Path(__file__).resolve().parents[3]


def psnr_mse(mse):
    """PSNR for normalized [-1, 1] tensors (data range 2). Uncapped."""
    return 10.0 * np.log10(4.0 / max(float(mse), 1e-12))


def psnr_unit(mse):
    """PSNR for [0, 1] tensors (data range 1). Uncapped (no 30 dB ceiling)."""
    return 10.0 * np.log10(1.0 / max(float(mse), 1e-12))


def _resolve_clip_file(path):
    """Portable clip resolution: local path, data-root rebase, or shard basename."""
    p = Path(path)
    if p.exists():
        return p
    parts = p.parts
    if "data" in parts:
        i = len(parts) - 1 - parts[::-1].index("data")
        q = ROOT.joinpath(*parts[i:])
        if q.exists():
            return q
    for sub in ("shards/train", "shards/test"):
        q = ROOT / "data" / "supertux_l1_48" / sub / p.name
        if q.exists():
            return q
    return p


def _run_family(stem):
    toks = stem.split("_")
    if len(toks) > 2 and toks[0] == "runs" and toks[1] == "l1":
        return toks[2]
    return toks[0]


def _split_paths(data_root, split):
    """(shards split dir, valid dir) for a requested eval split."""
    shard_split = "train" if split == "val" else "test"
    return shard_split, data_root / "valid" / split


def _load_render_clips(manifest_path, split, need, span):
    """Load and STRICTLY validate a short render clip manifest.

    Reuses rollout_eval-style checks: manifest metadata (need/split), file in the
    requested split, in-bounds start, C+T span present, holdout/validity mask,
    and action length. Any violation raises SystemExit (no silent acceptance).
    """
    data = json.loads(Path(manifest_path).read_text())
    if int(data.get("need", -1)) != int(need):
        raise SystemExit(f"render manifest need={data.get('need')} != required {need}")
    if data.get("split") != split:
        raise SystemExit(f"render manifest split={data.get('split')!r} != requested {split!r}")
    clips = []
    for c in data.get("clips", []):
        f = _resolve_clip_file(c["file"])
        if not f.exists():
            raise SystemExit(f"render clip manifest references missing file: {f}")
        parts = f.parts
        if "shards" not in parts:
            raise SystemExit(f"render clip is not under shards/<split>: {f}")
        i = parts.index("shards")
        data_root = pathlib.Path(*parts[:i])
        shard_split = parts[i + 1]
        expected_split = "train" if split == "val" else "test"
        if shard_split != expected_split:
            raise SystemExit(
                f"render clip shards/{shard_split} does not match split={split} "
                f"(expected shards/{expected_split}): {f}")
        start = int(c["start"])
        if start < 0:
            raise SystemExit(f"render clip has negative start: {c}")
        clip = np.load(f, mmap_mode="r")
        if start + span > len(clip):
            raise SystemExit(f"render clip start {start}+{span} out of bounds "
                             f"(len {len(clip)}): {f}")
        vpath = _split_paths(data_root, split)[1] / f.name
        if not vpath.exists():
            raise SystemExit(f"render clip missing validity mask: {vpath}")
        valid = np.load(vpath, mmap_mode="r")
        if len(valid) < start + span:
            raise SystemExit(f"render clip validity mask too short: {vpath}")
        if not bool(valid[start:start + span].all()):
            raise SystemExit(f"render clip span [{start}:{start + span}] violates the "
                             f"{split} holdout/validity mask: {f}")
        act_path = data_root / "actions" / shard_split / f.name
        if not act_path.exists():
            raise SystemExit(f"render clip missing actions file: {act_path}")
        # target actions use act[start+C-1 : start+C-1+T] -> need start+span-1 rows
        need_act = start + span - 1
        if len(np.load(act_path, mmap_mode="r")) < need_act:
            raise SystemExit(f"render clip actions too short: {act_path} "
                             f"(need {need_act} rows)")
        clips.append({"file": str(f), "start": start,
                      "run": c.get("run", f.stem),
                      "actions": str(act_path)})
    if not clips:
        raise SystemExit(f"render clip manifest is empty: {manifest_path}")
    return clips


def repeat_last_mse(ctx, gt):
    """MSE of the repeat-last baseline; shapes must match exactly (no broadcast)."""
    last = ctx[:, :, -1]
    assert last.dim() == 4, last.shape
    assert last.shape == gt.shape, (last.shape, gt.shape)
    a = (last + 1) / 2
    b = (gt + 1) / 2
    return float(((a - b) ** 2).mean())


def _bootstrap_ci(vals, n=2000, seed=0):
    """95% percentile bootstrap CI of the mean."""
    arr = np.asarray(vals, dtype=float)
    if arr.size == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(n, arr.size), replace=True).mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def grad_terms(pred, gt):
    """pred/gt normalized (N,3,H,W) -> (e_ratio, edge_l1, mask) on the full frame."""
    gx_p = pred[..., :, 1:] - pred[..., :, :-1]
    gy_p = pred[..., 1:, :] - pred[..., :-1, :]
    gx_g = gt[..., :, 1:] - gt[..., :, :-1]
    gy_g = gt[..., 1:, :] - gt[..., :-1, :]
    ep = gx_p.abs().mean() + gy_p.abs().mean()
    eg = gx_g.abs().mean() + gy_g.abs().mean()
    edge = ((gx_p - gx_g).abs().mean() + (gy_p - gy_g).abs().mean()) * 0.5
    return float(ep / max(eg, 1e-6)), float(edge)


def one_chunk_quality(model, ctx, gt, acts, cfg, dev, seed=9000):
    T = cfg["data"]["target"]
    # fixed CPU-generated noise so CUDA and MPS runs receive identical draws
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    b, c, _, h, w = ctx.shape
    eps = torch.randn(b, c, T, h, w, generator=g).to(dev)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16,
                                         enabled=dev.type == "cuda"):
        pred = sample_chunk(model, ctx, steps=1, actions=acts, eps=eps)
    rows = []
    for h in range(T):
        p, gt_h = pred[:, :, h].float(), gt[:, :, h].float()
        pn, gn = (p + 1) / 2, (gt_h + 1) / 2
        mse = float(((pn - gn) ** 2).mean())
        ratio, edge = grad_terms(pn, gn)
        try:
            lp = float(lpips_fn(p, gt_h))  # LPIPS expects [-1, 1]
        except Exception as exc:
            raise RuntimeError(f"LPIPS failed: {exc}") from exc
        if not math.isfinite(lp):
            raise RuntimeError("LPIPS returned non-finite value")
        rows.append({"h": h + 1, "mse": mse, "psnr": psnr_unit(mse),
                     "ssim": float(ssim(p, gt_h)), "lpips": lp,
                     "grad_ratio": ratio, "edge_l1": edge})
    return rows, pred


def moving_edge(pred_frames, gt_frames):
    """Edge error / gradient ratio on pixels whose GT changed (moving regions)."""
    ratios, edges, cov = [], [], []
    for i in range(1, pred_frames.shape[0]):
        g = gt_frames[i].float()
        prev = gt_frames[i - 1].float()
        mask = (g - prev).abs().mean(0) > (2.0 / 127.5)
        if int(mask.sum()) < 8:
            continue
        p = pred_frames[i].float()
        gxp = p[..., :, 1:] - p[..., :, :-1]
        gyp = p[..., 1:, :] - p[..., :-1, :]
        gxg = g[..., :, 1:] - g[..., :, :-1]
        gyg = g[..., 1:, :] - g[..., :-1, :]
        mx, my = mask[:, 1:], mask[1:, :]
        if int(mx.sum()) == 0 or int(my.sum()) == 0:
            continue
        ep = float(gxp.abs().mean(0)[mx].mean() + gyp.abs().mean(0)[my].mean())
        eg = float(gxg.abs().mean(0)[mx].mean() + gyg.abs().mean(0)[my].mean())
        edge = float(((gxp - gxg).abs().mean(0)[mx].mean() + (gyp - gyg).abs().mean(0)[my].mean()) * 0.5)
        ratios.append(ep / max(eg, 1e-6))
        edges.append(edge)
        cov.append(float(mask.float().mean()))
    return (float(np.mean(ratios)) if ratios else None,
            float(np.mean(edges)) if edges else None,
            float(np.mean(cov)) if cov else None)


def rollout(model, ctx, acts, chunks, T, dev, reset_gt=None, eps_seed=None):
    parts = []
    cur = ctx
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16,
                                         enabled=dev.type == "cuda"):
        for k in range(chunks):
            if k > 0 and reset_gt is not None:
                cur = reset_gt(k)
            a = acts[:, k * T:(k + 1) * T]
            eps = None
            if eps_seed is not None:
                g = torch.Generator(device="cpu")
                g.manual_seed(int(eps_seed) + k)
                b, c, _, h, w = cur.shape
                eps = torch.randn(b, c, T, h, w, generator=g).to(dev)
            p = sample_chunk(model, cur, steps=1, actions=a, eps=eps)
            parts.append(p.float())
            cur = torch.cat([cur[:, :, p.shape[2]:], p.detach()], dim=2)
    return torch.cat(parts, dim=2)


def pooled(res, gts, hs):
    err = res[:, :, :, :, :]
    return float(F.mse_loss(err, gts).item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--chunks", type=int, default=25)  # 5 s at T=4
    ap.add_argument("--limit", type=int, default=24)
    ap.add_argument("--render-clips-file", default=None,
                    help="optional short-span clip manifest for the h1-T render metric")
    ap.add_argument("--out", default="reports/quality.json")
    args = ap.parse_args()

    dev = require_accelerator("quality_eval")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = build_model(cfg).to(dev)
    model.load_state_dict(ck.get("ema") or ck["model"])
    model.eval()
    C, T = cfg["data"]["context"], cfg["data"]["target"]
    need = C + args.chunks * T
    root = ROOT / "data" / "supertux_l1_48"
    split_dir = "train" if args.split == "val" else "test"
    ds = WindowDataset(str(root / "shards"), context=C, target=T,
                       files_split=split_dir, valid_root=str(root / "valid"),
                       valid_split=args.split, actions_root=str(root / "actions"),
                       use_event_weights=False, use_dedup=False)

    def _list_clips(span, limit):
        out = []
        for f in ds.files:
            vp = ds.valid_root / f.name
            if not vp.exists():
                continue
            valid = np.load(vp, mmap_mode="r")
            clip = np.load(f, mmap_mode="r")
            if len(clip) < span:
                continue
            starts = [s0 for s0 in range(0, len(clip) - span + 1)
                      if valid[s0:s0 + span].all()]
            if not starts:
                continue
            out.append({"file": str(f), "start": int(starts[len(starts) // 2]),
                        "run": f.stem})
            if len(out) >= limit:
                break
        return out

    stab_clips = _list_clips(need, args.limit)
    render_clips = stab_clips
    render_explicit = args.render_clips_file is not None
    if args.render_clips_file:
        render_clips = _load_render_clips(args.render_clips_file,
                                          split=args.split, need=C + T, span=C + T)
    else:
        print("WARNING: --render-clips-file not given; using the default stability "
              "cohort for the render metric (may be unrepresentative: sorted files)")
    families = sorted({_run_family(c["run"]) for c in render_clips})
    runs = sorted({c["run"] for c in render_clips})
    print(f"render cohort ({'explicit manifest' if render_explicit else 'DEFAULT'}): "
          f"{len(render_clips)} clips across {len(families)} families: {families}")
    print(f"render cohort runs: {runs}")
    print(f"{len(render_clips)} render clips | {len(stab_clips)} stability clips | "
          f"stability span {need} frames ({need / 20:.1f}s)")

    q_rows = []
    mov = {"grad_ratio": [], "edge_l1": [], "coverage": []}
    h_model, h_repeat = {}, {}
    per_clip_delta = []
    with torch.no_grad():
        for c in render_clips:
            span = C + T
            clip = np.load(c["file"], mmap_mode="r")[c["start"]:c["start"] + span]
            act_path = Path(c["actions"]) if c.get("actions") else (
                ds.actions_root / Path(c["file"]).name)
            act = np.load(act_path)[c["start"]:c["start"] + span]
            x = torch.from_numpy(np.ascontiguousarray(clip)).permute(3, 0, 1, 2).float()
            ctx = x[:, :C][None].to(dev) / 127.5 - 1
            gt = x[:, C:C + T][None].to(dev) / 127.5 - 1
            acts = torch.from_numpy(target_actions(act[None], C, T)).to(dev)
            rows, pred = one_chunk_quality(model, ctx, gt, acts, cfg, dev,
                                           seed=9000 + len(q_rows))
            q_rows.append({k: float(np.mean([r[k] for r in rows]))
                           for k in ("mse", "psnr", "ssim", "lpips",
                                     "grad_ratio", "edge_l1")})
            for r in rows:
                h_model.setdefault(r["h"], []).append(r["psnr"])
            for h in range(1, T + 1):
                h_repeat.setdefault(h, []).append(
                    psnr_unit(repeat_last_mse(ctx, gt[:, :, h - 1])))
            per_clip_delta.append(float(np.mean(
                [h_model[h][-1] - h_repeat[h][-1] for h in range(1, T + 1)])))
            gt_frames = gt[0].permute(1, 0, 2, 3)
            pred_frames = pred[0].permute(1, 0, 2, 3)
            r, e, cov = moving_edge(pred_frames, gt_frames)
            if r is not None:
                mov["grad_ratio"].append(r)
                mov["edge_l1"].append(e)
                mov["coverage"].append(cov)

    roll = {"free": [], "repeat": [], "reset": []}
    hs = [20, 60, 100]
    with torch.no_grad():
        for c in stab_clips:
            clip = np.load(c["file"], mmap_mode="r")[c["start"]:c["start"] + need]
            act = np.load(ds.actions_root / Path(c["file"]).name)[
                c["start"]:c["start"] + need]
            x = torch.from_numpy(np.ascontiguousarray(clip)).permute(3, 0, 1, 2).float()
            ctx = x[:, :C][None].to(dev) / 127.5 - 1
            acts_all = torch.from_numpy(
                target_actions(act[None], C, args.chunks * T)).to(dev)
            free = rollout(model, ctx, acts_all, args.chunks, T, dev, eps_seed=4242)
            gt_all = (x[:, C:C + args.chunks * T][None].to(dev) / 127.5 - 1)

            def reset_ctx(k):
                return (x[:, C + k * T - C:C + k * T][None].to(dev) / 127.5 - 1)

            reset = rollout(model, ctx, acts_all, args.chunks, T, dev,
                            reset_gt=reset_ctx, eps_seed=4242)
            last = ctx[:, :, -1:]
            rep = last.expand(-1, -1, args.chunks * T, -1, -1)
            for h in hs:
                if h > args.chunks * T:
                    continue
                roll["free"].append(float(
                    ((free[:, :, h - 1] - gt_all[:, :, h - 1]) ** 2).mean()))
                roll["repeat"].append(float(
                    ((rep[:, :, h - 1] - gt_all[:, :, h - 1]) ** 2).mean()))
                roll["reset"].append(float(
                    ((reset[:, :, h - 1] - gt_all[:, :, h - 1]) ** 2).mean()))

    agg = {k: float(np.mean([r[k] for r in q_rows]))
           for k in ("mse", "psnr", "ssim", "lpips", "grad_ratio", "edge_l1")}
    motion = {k: (float(np.mean(v)) if v else None) for k, v in mov.items()}
    repeat_stats = {
        "model_psnr": float(np.mean([np.mean(v) for v in h_model.values()])),
        "repeat_psnr": float(np.mean([np.mean(v) for v in h_repeat.values()])),
        "delta_per_clip": float(np.mean(per_clip_delta)) if per_clip_delta else None,
        "delta_ci": _bootstrap_ci(per_clip_delta),
        "per_horizon_delta": {str(h): float(np.mean(
            [h_model[h][i] - h_repeat[h][i] for i in range(len(h_model[h]))]))
            for h in sorted(h_model)},
    }
    stability = {}
    per_h = len([h for h in hs if h <= args.chunks * T])
    for j, h in enumerate([h for h in hs if h <= args.chunks * T]):
        vals = {k: [roll[k][j + i * per_h] for i in range(len(stab_clips))]
                for k in ("free", "repeat", "reset")}
        stability[f"h{h}"] = {
            "free_mse": float(np.mean(vals["free"])),
            "free_psnr": psnr_mse(float(np.mean(vals["free"]))),
            "repeat_mse": float(np.mean(vals["repeat"])),
            "reset_mse": float(np.mean(vals["reset"])),
            "free_over_reset": float(np.mean(vals["free"]) / max(np.mean(vals["reset"]), 1e-9)),
        }
    res = {"ckpt": args.ckpt, "render_clips": len(render_clips),
           "render_cohort": {"explicit_manifest": render_explicit,
                             "families": families, "runs": runs},
           "stability_clips": len(stab_clips), "span_frames": need,
           "render_clip_detail": [{"file": c["file"], "start": c["start"],
                                   "run": c["run"]} for c in render_clips],
           "stability_clip_detail": [{"file": c["file"], "start": c["start"],
                                      "run": c["run"]} for c in stab_clips],
           "one_chunk": agg, "one_chunk_vs_repeat": repeat_stats,
           "motion": motion, "stability": stability}
    op = Path(args.out)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.with_suffix(".json").write_text(json.dumps(res, indent=1))
    rs = repeat_stats
    lines = ["# Quality evaluation", "",
             f"- ckpt `{args.ckpt}` | {len(render_clips)} render clips "
             f"({'explicit' if render_explicit else 'DEFAULT cohort'}) | "
             f"families: {', '.join(families)} | "
             f"{len(stab_clips)} stability clips | span {need} frames "
             f"({need / 20:.1f}s)",
             f"- h1-h{T} PSNR {agg['psnr']:.2f} | SSIM {agg['ssim']:.3f} | "
             f"LPIPS {agg['lpips']:.3f} | grad-ratio {agg['grad_ratio']:.3f} | "
             f"edge-L1 {agg['edge_l1']:.4f}",
             f"- paired vs repeat-last: model {rs['model_psnr']:.2f} dB / "
             f"repeat {rs['repeat_psnr']:.2f} dB / delta "
             f"{rs['delta_per_clip']:+.2f} dB "
             f"(95% CI {rs['delta_ci'][0]:+.2f} .. {rs['delta_ci'][1]:+.2f})",
             f"- moving-region grad-ratio {motion['grad_ratio']} | "
             f"edge-L1 {motion['edge_l1']} | coverage {motion['coverage']}", ""]
    for h, v in stability.items():
        lines.append(f"- {int(h[1:]) / 20:.1f}s: free {v['free_psnr']:.2f} dB / "
                     f"repeat {psnr_mse(v['repeat_mse']):.2f} dB / reset "
                     f"{psnr_mse(v['reset_mse']):.2f} dB | free/reset {v['free_over_reset']:.2f}")
    op.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
