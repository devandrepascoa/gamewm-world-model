"""Train the goal-v6 diffusion-forcing transformer on the native 96x64 dataset.

Reuses everything around the model and changes only the network:
  * data: ``native96`` sampler with the strata weights and exact mirroring built earlier
  * windows: 5 frames = 4 context + 1 target, actions in the same five-slot convention
  * objective: diffusion forcing (half fully noised windows, half deployment-like histories)
  * deploy/val: 3-step Euler at sigma_max 5 / sigma_min 0.002 / rho 7 against ground truth
  * outputs: ``metrics.csv`` + ``log.csv`` + checkpoints in the dashboard's standard layout

Run:
    GAMEWM_ROOT=$PWD/data/mix_l16 PYTHONPATH=/tmp/gw-edm96/src python -m gamewm.train.dit96_train \
        --steps 500000 --out data/ckpt/dit96_v6
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from gamewm.data.native96 import Native96
from gamewm.models.dit96 import (CTX, FRAMES, HEIGHT, SIGMA_DATA, SIGMA_MIN, WIDTH,
                                 DiffForcingTransformer, df_batch_loss)

MET_COLS = ["step", "loss", "lr", "s_per_update", "val_psnr", "test_psnr", "clean_frac", "val_denoise"]

# the parent U-Net reports a SINGLE-STEP DENOISE from a noisy copy of the target at these sigmas, which
# is a much easier task than sampling from pure noise. Both are logged: val_psnr is deployment-like
# (3-step Euler from noise) and val_denoise is what the 34.93 dB floor was measured with.
VAL_SIGMAS = (0.05, 0.2, 0.5, 1.0)


def euler_sample(model, ctx, act5, steps=3, sigma_max=5.0, sigma_min=SIGMA_MIN, rho=7.0, generator=None, init="unit"):
    """Sample the 5th frame from 4 clean context frames. ctx (B,4,3,H,W); act5 (B,5)."""
    b = ctx.shape[0]
    dev = ctx.device
    idx = torch.arange(steps, device=dev, dtype=torch.float32)
    t = (sigma_max ** (1 / rho) + idx / max(steps - 1, 1) *
         (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    t = torch.cat([t, torch.zeros(1, dtype=torch.float32, device=dev)])
    _e = torch.randn(ctx[:, -1].shape, device=dev, generator=generator)
    x = _e if init == "unit" else (_e * t[0] if init == "sigma" else ctx[:, -1] + _e * t[0])
    ctx_sig = torch.full((b, CTX), SIGMA_MIN, device=dev)
    for i in range(steps):
        sig = torch.cat([ctx_sig, t[i].reshape(1, 1).expand(b, 1).to(dev)], dim=1)
        full = torch.cat([ctx, x.unsqueeze(1)], dim=1)
        d = model.denoise(full, sig, act5)[:, -1]
        x = x + (t[i + 1] - t[i]) * (x - d) / t[i]
    return x.unsqueeze(1)


def psnr_u8(a, b):
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 99.0 if mse < 1e-9 else 10.0 * math.log10(255.0 ** 2 / mse)


def to_u8(x):
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).cpu().numpy()


def lr_at(step, base, warmup, min_frac, total):
    if warmup > 0 and step < warmup:
        return base * (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    prog = min(max(prog, 0.0), 1.0)
    return base * (min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * prog)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--steps", type=int, default=500_000)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr-warmup-steps", type=int, default=5000)
    ap.add_argument("--lr-min-frac", type=float, default=0.1)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--mirror-prob", type=float, default=0.5)
    ap.add_argument("--strata-weights", default="0.30,0.20,0.30,0.20")
    ap.add_argument("--ckpt-every", type=int, default=10_000)
    ap.add_argument("--val-every", type=int, default=2_500)
    ap.add_argument("--val-batch", type=int, default=8)
    ap.add_argument("--media-every", type=int, default=500,
                    help="dashboard media cadence (standing rule: 500 with 5 contexts)")
    ap.add_argument("--media-contexts", type=int, default=5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--sampler-init", default="unit", choices=["unit", "sigma", "last"],
                    help="primary deployment initialisation; the review's recipe uses unit noise, "
                         "matching the vendored U-Net sampler")
    ap.add_argument("--clean-frac", type=float, default=0.625,
                    help="share of windows whose four context frames are exactly clean")
    ap.add_argument("--hist-sigma-max", type=float, default=0.06)
    ap.add_argument("--max-step-sec", type=float, default=0.14,
                    help="duty-cycle cap: sleep after each update so it cannot exceed this wall time. "
                         "The laptop hit 87 C at 0.089 s/update with the GPU pinned at 100 %%; the cap "
                         "trades ~35 %% throughput for ~10 C.")
    ap.add_argument("--probe-every", type=int, default=500,
                    help="copy-vs-motion probe cadence (goal v6 instrumentation 3)")
    ap.add_argument("--probe-data", default=None,
                    help="comma-separated held-out roots for the probe (stand + reversal)")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root = os.environ.get("GAMEWM_ROOT")
    if not root:
        raise SystemExit("GAMEWM_ROOT must point at a dataset root")
    dev = torch.device(args.device)
    strata = tuple(float(x) for x in args.strata_weights.split(","))
    rng = np.random.default_rng(args.seed)

    train_ds = Native96("train", "train", root=root)
    val_ds = Native96("train", "valid_val", root=root)
    # the test split has no valid_val holdout of its own; sample it unvalidated (as psnr_probe does)
    test_ds = Native96("test", "train", root=root)

    model = DiffForcingTransformer().to(dev)
    ema = DiffForcingTransformer().to(dev)
    ema.load_state_dict(model.state_dict())
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    step0 = 0
    if args.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev)
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]); step0 = int(ck.get("step", 0))
        print("[dit96] resumed at step %d" % step0, flush=True)

    n_params = sum(p.numel() for p in model.parameters())
    print("[dit96] params %.3f M | tokens %d/frame | batch %d x accum %d | steps %d"
          % (n_params / 1e6, 96, args.micro_batch, args.grad_accum, args.steps), flush=True)
    (out / "config.json").write_text(json.dumps({
        "model": "dit96_v6", "params": n_params, "frames": FRAMES, "height": HEIGHT, "width": WIDTH,
        "lr": args.lr, "warmup": args.lr_warmup_steps, "min_frac": args.lr_min_frac,
        "micro_batch": args.micro_batch, "grad_accum": args.grad_accum,
        "mirror_prob": args.mirror_prob, "strata_weights": list(strata),
        "data_root": str(root), "steps": args.steps}, indent=1))

    met_path = out / "metrics.csv"
    log_path = out / "log.csv"
    if not met_path.exists():
        with met_path.open("w", newline="") as fh:
            csv.writer(fh).writerow(MET_COLS)
    log_fh = log_path.open("w", newline="")
    log_w = csv.writer(log_fh); log_w.writerow(["step", "loss", "lr", "s_per_update", "phase"])

    from gamewm.eval.probe96 import collect as probe_collect, probe as probe_run, summary as probe_sum
    from gamewm.models.loader96 import DitSampler
    probe_clips = []
    if args.probe_data:
        for item in args.probe_data.split(","):
            item = item.strip()
            if not item:
                continue
            kind = "stand_right" if "holdout" in item else "reversal"
            probe_clips += probe_collect(item, kind, 32, limit=2)
        print("[dit96] probe clips: %d" % len(probe_clips), flush=True)
    from gamewm.eval.action_fork import action_fork
    from gamewm.train.dit96_media import write_media_dit
    fork_path = out / "action.csv"
    if not fork_path.exists():
        with fork_path.open("w", newline="") as fh:
            csv.writer(fh).writerow(["step", "rms_delta", "dx_right", "dx_left", "dx_gap"])
    probe_path = out / "probe.csv"
    if probe_clips and not probe_path.exists():
        with probe_path.open("w", newline="") as fh:
            csv.writer(fh).writerow(["step", "n", "pan_err_med", "pan_model_med", "pan_gt_med",
                                     "mse_model_med", "mse_copy_med", "boundary_med", "success_rate"])

    def denoise_psnr(obs, tgt, act5):
        """Single-step denoise PSNR at the parent's validation sigmas (comparable to 35.13 dB)."""
        vals = []
        for sig in VAL_SIGMAS:
            s = torch.cat([torch.full((obs.shape[0], CTX), SIGMA_MIN, device=dev),
                           torch.full((obs.shape[0], 1), sig, device=dev)], dim=1)
            xn = tgt + torch.randn_like(tgt) * sig
            full = torch.cat([obs, xn.unsqueeze(1)], dim=1)
            with torch.no_grad():
                d = ema.denoise(full, s, act5)[:, -1]
            mse = float(((d.clamp(-1, 1) - tgt) ** 2).mean())
            vals.append(10.0 * math.log10(4.0 / max(mse, 1e-12)))
        return float(sum(vals) / len(vals))

    def evaluate(ds, tag, use_val=True):
        if ds is None:
            return float("nan")
        w = ds.sample(args.val_batch, rng, seq_targets=1, val=use_val)
        ctx = torch.from_numpy(np.ascontiguousarray(w.obs)).to(dev)   # already [-1,1]
        tgt = w.targets[:, 0]   # native96 already returns float32 in [-1,1]
        act5 = torch.from_numpy(w.act).to(dev)
        ema.eval()
        with torch.no_grad():
            pred = euler_sample(ema, ctx, act5, init=args.sampler_init)
        ema.train()
        p = psnr_u8(to_u8(pred[:, 0].float()), to_u8(torch.from_numpy(tgt).to(dev).float()))
        return p, denoise_psnr(ctx, torch.from_numpy(tgt).to(dev).float(), act5)

    gen = torch.Generator(device=dev)
    gen.manual_seed(args.seed + 1234)
    t_start = time.time()
    last_val = float("nan")
    for step in range(step0, args.steps):
        lr = lr_at(step, args.lr, args.lr_warmup_steps, args.lr_min_frac, args.steps)
        for g in opt.param_groups:
            g["lr"] = lr
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        ffull = []
        for _ in range(args.grad_accum):
            clip = train_ds.sample_clip(args.micro_batch, rng, length=FRAMES,
                                        strata_weights=strata, mirror_prob=args.mirror_prob)
            x = torch.from_numpy(np.ascontiguousarray(clip.frames)).to(dev)  # already [-1,1]
            if step == step0 and _ == 0:
                # the dataset hands over [-1,1] floats; dividing by 127.5 again turned every
                # training frame near-black and the model learned to output black. This guard
                # makes that class of mistake impossible to miss.
                assert float(x.std()) > 0.1, "training batch looks blank (std %.4f)" % float(x.std())
            act = torch.from_numpy(np.asarray(clip.act)).to(dev).long()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, info = df_batch_loss(model, x, act, generator=gen,
                                           clean_frac=args.clean_frac,
                                           hist_sigma_max=args.hist_sigma_max)
            (loss / args.grad_accum).backward()
            tot += float(loss.detach()); ffull.append(info["clean_frac"])
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(0.999).add_(pm.detach(), alpha=0.001)
        # thermal duty cycle: the cheap transformer pins the GPU at 100 % and overheats, unlike the
        # conv U-Net which was memory-bound. Cap the wall time per update.
        if args.max_step_sec > 0:
            _spent = time.time() - t0
            if _spent < args.max_step_sec:
                time.sleep(args.max_step_sec - _spent)
        dt = time.time() - t0
        loss_avg = tot / args.grad_accum
        if step % 25 == 0:
            print("[dit96] step %6d/%d loss %.4f lr %.2e %.3fs" % (step, args.steps, loss_avg, lr, dt), flush=True)
            log_w.writerow([step, "%.5f" % loss_avg, "%.3e" % lr, "%.4f" % dt, "train"]); log_fh.flush()
        if step > 0 and step % args.val_every == 0:
            last_val, vden = evaluate(val_ds, "val")
            tp, _ = evaluate(test_ds, "test", use_val=False)
            with met_path.open("a", newline="") as fh:
                csv.writer(fh).writerow([step, "%.5f" % loss_avg, "%.3e" % lr, "%.4f" % dt,
                                         "%.3f" % last_val, "%.3f" % tp,
                                         "%.2f" % (sum(ffull) / len(ffull)),
                                         "%.3f" % vden])
            print("[dit96] VAL step %d sample %.3f | test %.3f | denoise %.3f (parent protocol)"
                  % (step, last_val, tp, vden), flush=True)
        if step > 0 and step % args.media_every == 0:
            _droot = Path(root) / "data" / "supertux_l1_96_16"
            write_media_dit(DitSampler(ema), _droot, out, step, contexts=args.media_contexts)
        if step > 0 and step % args.probe_every == 0:
            fx = torch.from_numpy(np.ascontiguousarray(clip.frames)).to(dev)
            fa = torch.from_numpy(np.asarray(clip.act)).to(dev).long()
            fk = action_fork(ema, fx, fa, SIGMA_MIN, dev)
            with fork_path.open("a", newline="") as fh:
                csv.writer(fh).writerow([step, "%.4f" % fk["rms_delta"], "%.3f" % fk["dx_right"],
                                         "%.3f" % fk["dx_left"], "%.3f" % fk["dx_gap"]])
            if step % (args.probe_every * 10) == 0:
                print("[dit96] FORK step %d rms %.4f dx_gap %+.3f" % (step, fk["rms_delta"], fk["dx_gap"]), flush=True)
        if probe_clips and step > 0 and step % args.probe_every == 0:
            rows = probe_run(DitSampler(ema), probe_clips, steps=32)
            sm = probe_sum(rows)
            with probe_path.open("a", newline="") as fh:
                csv.writer(fh).writerow([step, sm["n"], "%.3f" % sm["pan_err_med"],
                                         "%.3f" % sm["pan_model_med"], "%.3f" % sm["pan_gt_med"],
                                         "%.1f" % sm["mse_model_med"], "%.1f" % sm["mse_copy_med"],
                                         "%.3f" % sm["boundary_med"], "%.2f" % sm["success_rate"]])
            print("[dit96] PROBE step %d pan_err %+.2f success %.2f boundary %.2f"
                  % (step, sm["pan_err_med"], sm["success_rate"], sm["boundary_med"]), flush=True)
        if step > 0 and step % args.ckpt_every == 0:
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(),
                        "opt": opt.state_dict(), "step": step, "args": vars(args)},
                       out / ("ckpt_%07d.pt" % step))
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(),
                        "opt": opt.state_dict(), "step": step, "args": vars(args)}, out / "last.pt")
            print("[dit96] ckpt %d" % step, flush=True)
    torch.save({"model": model.state_dict(), "ema": ema.state_dict(),
                "opt": opt.state_dict(), "step": args.steps, "args": vars(args)}, out / "final.pt")
    print("[dit96] done in %.2f h" % ((time.time() - t_start) / 3600), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
