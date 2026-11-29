"""Train and calibrate the frame tokenizer on CUDA using native windows."""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from gamewm.data.native96 import Native96
from gamewm.models.latent96_tokenizer import Tokenizer96, from_uint8, to_uint8
from gamewm.train.latent96_common import (
    BudgetExpired, ThermalGuard, amp, check_media, configure, csv_row, lock_run, long_clip, psnr,
    reconstruct_clip, recover_csv, restore_rng, rng_state, runtime, save_checkpoint, setup_cuda,
    training_clip, write_media,
)

VAL_WINDOWS = 128
WINDOW_BATCH = 4


def pixels(dataset, rng, augment=False):
    clip = (training_clip(dataset, WINDOW_BATCH, rng) if augment
            else dataset.sample_clip(WINDOW_BATCH, rng, length=5))
    return torch.from_numpy(clip.frames).flatten(0, 1)


@torch.inference_mode()
def report(model, train, val, guard):
    rng = np.random.default_rng(96)
    mse = []
    for _ in range(VAL_WINDOWS // 4):
        guard()
        rgb = pixels(val, rng).cuda()
        with amp():
            reconstructed = from_uint8(to_uint8(model(rgb)))
        mse.append((reconstructed - rgb).square().mean(dim=(1, 2, 3)))
    values = torch.cat(mse)
    reconstruction_psnr = psnr(values.mean()).item()
    mean_frame_psnr = psnr(values).mean().item()
    rng = np.random.default_rng(97)
    moments = []
    for _ in range(16):
        guard()
        with amp():
            raw = model.encoder(pixels(train, rng).cuda()).float()
        moments.append(torch.stack((raw.mean((0, 2, 3)), raw.square().mean((0, 2, 3)))))
    center, second = torch.stack(moments).mean(0).view(2, 1, model.channels, 1, 1)
    model.center.copy_(center)
    model.scale.copy_(0.5 / (second - center.square()).clamp_min(1e-6).sqrt())
    return reconstruction_psnr, mean_frame_psnr, values.mean().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--deadline", type=float, help="absolute Unix timestamp shared with the world run")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.deadline is not None and not math.isfinite(args.deadline):
        parser.error("--deadline must be a finite Unix timestamp")
    if args.steps < 1:
        parser.error("--steps must be positive")
    setup_cuda()
    guard = ThermalGuard(args.deadline)
    guard.read()
    check_media()
    lock = lock_run(args.out, args.resume)
    with lock:
        train(args, guard)


def train(args, guard):
    out = args.out
    ds = Native96()
    configure(out, {"train": {"steps": args.steps}, "model": "latent96_tokenizer",
                    "dataset": str(ds.data.resolve()), "deadline": args.deadline}, args.resume)
    validation = Native96("test", "train", root=ds.root)
    val_clip, _ = long_clip(validation, 101)
    train_clip, _ = long_clip(ds, 102)
    rng = np.random.default_rng(61)
    torch.manual_seed(61)
    guard()
    model = Tokenizer96().cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
    step = 0
    if args.resume:
        state = torch.load(out / "latest.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        restore_rng(rng, state)
        step = state["step"]
        recover_csv(out, step)
    def publish(loss, seconds):
        measured, frame_mean, mse = report(model, ds, validation, guard)
        for ctx, clip in enumerate((val_clip, train_clip)):
            gt = clip[:, 4:]
            pred = reconstruct_clip(model, gt, guard)
            write_media(out, step, ctx, gt, pred, training=bool(ctx))
        guard.read()
        csv_row(out / "metrics.csv", {
            "step": step, "val_loss": mse, "val_psnr": measured,
            "mean_frame_psnr": frame_mean, "val_windows": VAL_WINDOWS,
        })
        save_checkpoint(out / "latest.pt", {
            "kind": "latent96_tokenizer", "step": step, "model": model.state_dict(),
            "optimizer": opt.state_dict(), "val_psnr": measured, **rng_state(rng),
        })
        runtime(out, step, args.steps, loss, seconds, guard)
        print(f"tokenizer step={step} heldout_windows={VAL_WINDOWS} "
              f"recon_psnr={measured:.3f}dB mean_frame_psnr={frame_mean:.3f}dB "
              f"s_per_update={seconds:.4f}", flush=True)
    if not args.resume:
        publish(0, 0)
    while step < args.steps:
        start = time.monotonic()
        guard()
        rgb = pixels(ds, rng, augment=True).cuda().contiguous(memory_format=torch.channels_last)
        opt.zero_grad(set_to_none=True)
        with amp():
            recon = model(rgb).float()
        loss = F.mse_loss(recon, rgb) + 0.10 * F.l1_loss(recon, rgb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        value = loss.item()
        step += 1
        seconds = time.monotonic() - start
        csv_row(out / "log.csv", {"step": step, "loss": value, "s_per_step": seconds})
        if step % 500 == 0 or step == args.steps:
            publish(value, seconds)


if __name__ == "__main__":
    try:
        main()
    except BudgetExpired:
        raise SystemExit("shared wall-clock deadline expired during tokenizer phase")
