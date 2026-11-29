"""Train the latent SuperTux world model. Use scripts/detach.sh on the laptop."""
import argparse
from copy import deepcopy
import hashlib
import math
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

from gamewm.data.native96 import Native96
from gamewm.models.latent96_tokenizer import Tokenizer96, from_uint8, to_uint8
from gamewm.models.latent96_world import LatentWorld96, edm_loss, next_frame, rollout
from gamewm.train.latent96_common import (
    BudgetExpired, STRATA, ThermalGuard, amp, check_media, configure, csv_row, lock_run, long_clip,
    mirror_windows, psnr, recover_csv, restore_rng, rng_state, runtime, save_checkpoint, setup_cuda,
    training_clip, write_media,
)

SIGMAS = (0.05, 0.20, 0.50, 1.0)
MICRO = 4
ACCUM = 2
BUDGET = 9 * 3600


def verified_batch(dataset):
    sample = dataset.sample_clip(32, np.random.default_rng(103), length=5)
    for run, start, slots in zip(sample.run_ids, sample.starts, sample.act):
        if not np.array_equal(slots, dataset.actions(run)[start - 1:start + 4]):
            raise RuntimeError("validation action slots are misaligned")
    # Exercise the augmentation used by the real training path on the same windows.
    mirror = mirror_windows(dataset.sample_clip(32, np.random.default_rng(103), length=5),
                            np.ones(32, dtype=bool))
    directions = sample.act >> 2
    expected = np.where(directions > 0, 3 - directions, 0) * 4 + (sample.act & 3)
    if not np.array_equal(expected, mirror.act) or not np.array_equal(sample.frames[..., ::-1], mirror.frames):
        raise RuntimeError("native mirrored frames or action slots are misaligned")
    return torch.from_numpy(sample.frames), torch.from_numpy(sample.act)


def learning_rate(step, steps):
    warmup = min(1000, max(1, steps // 10))
    if step <= warmup:
        return 2e-4 * step / warmup
    phase = (step - warmup) / (steps - warmup)
    return 2e-5 + 0.5 * (2e-4 - 2e-5) * (1 + math.cos(math.pi * phase))


@torch.inference_mode()
def evaluate(model, tokenizer, batch, clips, out, step, guard):
    mse = []
    losses = []
    action_deltas = []
    generator = torch.Generator(device="cuda").manual_seed(105)
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(104)
        for frames, actions in zip(*(t.split(MICRO) for t in batch)):
            guard()
            rgb, actions = frames.cuda(), actions.cuda()
            with amp():
                latent = tokenizer.encode_video(rgb)
                losses.append(edm_loss(model, latent, actions))
                noise = torch.randn(latent[:, -1].shape, device="cuda", generator=generator)
                errors = []
                for value in SIGMAS:
                    sigma = latent.new_zeros(latent.shape[:2])
                    sigma[:, -1] = value
                    noisy = torch.cat((latent[:, :-1], latent[:, -1:] + value * noise[:, None]), dim=1)
                    pixels = tokenizer.decode(model.denoise(noisy, sigma, actions)[:, -1])
                    errors.append((pixels - rgb[:, -1]).square().mean())
                mse.append(torch.stack(errors))
                if not action_deltas:
                    probe(model, latent, actions)
                    context = to_uint8(rgb[:, :4])
                    left, right = actions.clone(), actions.clone()
                    left[:, -1], right[:, -1] = 4, 8
                    a = next_frame(model, tokenizer, context, left, noise=noise)
                    b = next_frame(model, tokenizer, context, right, noise=noise)
                    action_deltas.append((from_uint8(a) - from_uint8(b)).square().mean().sqrt().item())

    h = psnr(torch.stack(mse).mean(0)).tolist()
    metrics = {
        "step": step, "val_loss": torch.stack(losses).mean().item(), "val_psnr": statistics.mean(h),
        **{f"val_h{i}": value for i, value in enumerate(h, 1)},
        "paired_lr_rms": action_deltas[0],
    }
    for ctx, (frames, actions) in enumerate(clips):
        guard()
        gt = frames[:, 4:]
        prediction = rollout(
            model, tokenizer, frames[:, :4].cuda(), actions.cuda(), before_step=guard, amp=amp,
            generator=torch.Generator(device="cuda").manual_seed(106 + ctx),
        ).cpu()
        write_media(out, step, ctx, gt, prediction, training=bool(ctx))
        if ctx == 0:
            error = (from_uint8(prediction) - from_uint8(gt)).square().mean((0, 2, 3, 4))
            metrics["rollout_psnr"] = psnr(error.mean()).item()
            for i in (1, 2, 3, 4, 5, 16, 32, 48):
                metrics[f"rollout_h{i}_psnr"] = psnr(error[i - 1]).item()
    return metrics


def probe(model, latent, actions):
    """Perturb a future frame, noise level and action together; earlier outputs must match."""
    sigma = latent.new_full(latent.shape[:2], 0.1)
    reference, _ = model.raw(latent, sigma, actions)
    changed, noise, commands = latent.clone(), sigma.clone(), actions.clone()
    changed[:, -1] += 2
    noise[:, -1] = 3
    commands[:, -1] = (commands[:, -1] + 1) % 12
    result, _ = model.raw(changed, noise, commands)
    torch.testing.assert_close(reference[:, :-1], result[:, :-1], atol=0.002, rtol=0)


def load_tokenizer(path, smoke):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["kind"] != "latent96_tokenizer" or state["step"] <= 0:
        raise ValueError("use a trained checkpoint from latent96_tokenizer_train")
    score = state["val_psnr"]
    if not math.isfinite(score) or (score < 35 and not smoke):
        raise ValueError(f"tokenizer reconstruction {score:.3f} dB failed the 35 dB gate")
    tokenizer = Tokenizer96().cuda().to(memory_format=torch.channels_last)
    tokenizer.load_state_dict(state["model"])
    if not torch.isfinite(tokenizer.scale).all() or (tokenizer.scale <= 0).any():
        raise ValueError("tokenizer has invalid calibration")
    print(f"tokenizer loaded step={state['step']} heldout_recon_psnr={score:.3f}dB", flush=True)
    return tokenizer.requires_grad_(False).eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--steps", type=int, help="optimizer update budget derived from GPU timing")
    parser.add_argument("--deadline", type=float, help="absolute deadline shared with tokenizer training")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="run exactly 20 updates and one media cycle")
    args = parser.parse_args()
    if args.deadline is not None and not math.isfinite(args.deadline):
        parser.error("--deadline must be a finite Unix timestamp")
    if args.smoke and (args.steps not in (None, 20) or args.resume):
        parser.error("--smoke uses a fresh run and exactly 20 updates")
    if args.smoke:
        args.steps = 20
    if args.steps is None or args.steps <= 0:
        parser.error("provide a positive measured --steps budget or --smoke")
    setup_cuda()
    check_media()
    with lock_run(args.out, args.resume):
        train(args)


def train(args):
    out = args.out
    state = torch.load(out / "latest.pt", map_location="cpu", weights_only=True) if args.resume else None
    deadline = (state["deadline"] if state else min(args.deadline or math.inf, time.time() + BUDGET))
    if state and args.deadline is not None and args.deadline != state["config_deadline"]:
        raise ValueError("resume must preserve the original absolute deadline")
    config_deadline = state["config_deadline"] if state else args.deadline
    guard = ThermalGuard(deadline)
    guard.read()
    guard.budget()
    digest = hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
    ds = Native96()
    manifest = hashlib.sha256((ds.data / "manifest.json").read_bytes()).hexdigest()
    configure(out, {
        "model": "latent96_world", "tokenizer_sha256": digest, "manifest_sha256": manifest,
        "dataset": str(ds.data.resolve()), "train": {
            "steps": args.steps, "micro": MICRO, "accumulation": ACCUM, "smoke": args.smoke,
        }, "deadline": config_deadline,
    }, args.resume)
    heldout = Native96("test", "train", root=ds.root)
    verified_batch(ds)
    batch = verified_batch(heldout)
    clips = (long_clip(heldout, 101), long_clip(ds, 102))
    rng = np.random.default_rng(62)
    torch.manual_seed(62)
    guard()
    tokenizer = load_tokenizer(args.tokenizer, args.smoke)
    model = LatentWorld96().cuda()
    ema = deepcopy(model).requires_grad_(False).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01, fused=True)
    step = 0
    if state:
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["optimizer"])
        restore_rng(rng, state)
        step = state["step"]
        recover_csv(out, step)
        del state
    print(f"model parameters={sum(p.numel() for p in model.parameters()):,} "
          f"micro={MICRO} accumulation={ACCUM} start_step={step} deadline={deadline:.0f}", flush=True)

    def checkpoint():
        payload = {
            "kind": "latent96_world", "step": step, "model": model.state_dict(),
            "ema": ema.state_dict(), "optimizer": opt.state_dict(), "deadline": deadline,
            "config_deadline": config_deadline, "tokenizer_sha256": digest, **rng_state(rng),
        }
        if step > 0 and step % 5000 == 0:
            save_checkpoint(out / f"step{step:07d}.pt", payload)
        save_checkpoint(out / "latest.pt", payload)

    def publish():
        start = time.monotonic()
        with TemporaryDirectory(prefix=".media-", dir=out) as staging:
            staging = Path(staging)
            metrics = evaluate(ema, tokenizer, batch, clips, staging, step, guard)
            samples = out / "samples"
            samples.mkdir(exist_ok=True)
            for media in (staging / "samples").iterdir():
                media.replace(samples / media.name)
        guard.read()
        csv_row(out / "metrics.csv", metrics)
        seconds = time.monotonic() - start
        print(f"media step={step} val_psnr={metrics['val_psnr']:.3f}dB "
              f"rollout_psnr={metrics['rollout_psnr']:.3f}dB "
              f"seconds={seconds:.3f} samples={out / 'samples'}", flush=True)
        return seconds

    ema_parameters = list(ema.parameters())
    parameters = list(model.parameters())
    elapsed, active = [], []
    media_seconds = 0.0
    try:
        if step == 0 and not args.smoke and not (out / "metrics.csv").is_file():
            checkpoint()
            publish()
        while step < args.steps:
            start = time.monotonic()
            waits = guard.wait_seconds
            opt.zero_grad(set_to_none=True)
            lr = learning_rate(step + 1, args.steps)
            opt.param_groups[0]["lr"] = lr
            losses = []
            for _ in range(ACCUM):
                guard()
                clip = training_clip(ds, MICRO, rng, strata_weights=STRATA)
                with torch.no_grad(), amp():
                    clean = tokenizer.encode_video(torch.from_numpy(clip.frames).cuda())
                with amp():
                    loss = edm_loss(model, clean, torch.from_numpy(clip.act).cuda())
                (loss / ACCUM).backward()
                losses.append(loss.detach())
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(ema_parameters, parameters, 0.001)
            loss_value = torch.stack(losses).mean().item()
            step += 1
            seconds = time.monotonic() - start
            elapsed.append(seconds)
            active.append(max(0, seconds - (guard.wait_seconds - waits)))
            if len(elapsed) > 500:
                elapsed.pop(0)
                active.pop(0)
            csv_row(out / "log.csv", {
                "step": step, "loss": loss_value, "lr": lr, "s_per_step": seconds,
                "temp": guard.temperature,
            })
            if args.smoke or step % 25 == 0:
                print(f"update={step}/{args.steps} loss={loss_value:.5f} "
                      f"s_per_update={seconds:.4f} pre_burst_temp={guard.temperature}C", flush=True)
            if step % 25 == 0 or step == args.steps:
                runtime(out, step, args.steps, loss_value, seconds, guard)
            if step % 500 == 0 or step == args.steps:
                media_seconds = publish()
                checkpoint()
                runtime(out, step, args.steps, loss_value, seconds, guard)
    except BudgetExpired:
        print(f"wall-clock deadline reached after {step} updates", flush=True)
        checkpoint()
        if args.smoke:
            raise
    if elapsed:
        steady = elapsed[5:] if args.smoke and len(elapsed) > 5 else elapsed
        active_steady = active[5:] if args.smoke and len(active) > 5 else active
        print(f"timing updates={len(steady)} mean_s_per_update={statistics.mean(steady):.4f} "
              f"mean_s_excluding_thermal_wait={statistics.mean(active_steady):.4f} "
              f"media_s_per_cycle={media_seconds:.3f} "
              f"peak_reserved_mib={torch.cuda.max_memory_reserved() / 2**20:.0f} "
              f"max_sampled_temp={guard.max_temperature}C", flush=True)


if __name__ == "__main__":
    main()
