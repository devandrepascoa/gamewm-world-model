"""Train or self-test the goal v9 codec on CUDA."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import yaml

from gamewm.data.native96 import Native96
from gamewm.models.residual96_codec import manifest_digest, rgb_float
from gamewm.models.residual96_world import require_cuda
from gamewm.models.vae96 import CHANNELS, EDGE_WEIGHT, KIND, KL_WEIGHT, LATENT_STD, LATENT_STD_FLOOR, PIXEL_SIGMAS, VAE96
from gamewm.train.residual96_eval import check_media, fixed_windows, frozen_rollout, psnr, write_media
from gamewm.train.residual96_runtime import (
    BudgetExpired, ThermalGuard, ThermalStop, atomic_text, csv_row, recover, run_lock, save_checkpoint,
)

BATCH = 32
REPORT_EVERY = 500
# Production uses the export self-test: clean RGB8 BF16 posterior-mean round trips
# on 128 fixed Native96 test/valid five-frame windows and their horizontal mirrors.
# Pool squared pixel errors before taking PSNR, across the clip and at frame five.
RECONSTRUCTION_FLOOR = 30.0


class TrainFrames:
    """Uniform valid training frames with bounded mmap-backed reads."""
    def __init__(self, ds):
        self.ds = ds
        indices = [np.flatnonzero(ds._valid(name, "valid") & ~ds._valid(name, "valid_val"))
                   for name in ds.names]
        if not any(len(part) for part in indices):
            raise ValueError("No train-only frames are available to learn the VAE")
        self.runs = np.repeat(np.arange(len(indices)), [len(part) for part in indices])
        self.indices = np.concatenate(indices)

    def sample(self, rng):
        picked = rng.integers(len(self.indices), size=BATCH)
        pixels = np.stack([self.ds.shard(run)[i]
                           for run, i in zip(self.runs[picked], self.indices[picked])])
        flips = rng.random(BATCH) < 0.5
        pixels[flips] = pixels[flips, :, ::-1]
        return torch.from_numpy(pixels).permute(0, 3, 1, 2)


def amp():
    return torch.autocast("cuda", dtype=torch.bfloat16)


def noisy_pixels(target, sigma, generator):
    offset = torch.randn((len(target), 3, 1, 1), device=target.device, generator=generator)
    noise = torch.randn(target.shape, device=target.device, generator=generator)
    return (target + 0.3 * offset) + sigma * noise


@torch.no_grad()
def calibrate(codec, frames, guard):
    """Fit per-channel mean/scale and the RGB-noise probe mapping on train only."""
    rng = np.random.default_rng(419)
    generator = torch.Generator(device="cuda").manual_seed(420)
    total = torch.zeros((2, CHANNELS), dtype=torch.float64)
    pixels = 0
    for _ in range(32):
        with guard.burst(), amp():
            rgb = rgb_float(frames.sample(rng).cuda())
            mean, _ = codec.posterior(rgb)
            flat = mean.transpose(0, 1).flatten(1).double()
            total += torch.stack((flat.sum(1), flat.square().sum(1))).cpu()
            pixels += flat.size(1)
    center, second = total / pixels
    with guard.burst():
        codec.center.copy_(center.reshape_as(codec.center))
        sd = (second - center.square()).clamp_min(0).sqrt().clamp_min(LATENT_STD_FLOOR)
        codec.scale.copy_((sd / LATENT_STD).reshape_as(codec.scale))
    rng = np.random.default_rng(421)
    energy = torch.zeros(len(PIXEL_SIGMAS), dtype=torch.float64)
    for _ in range(16):
        with guard.burst(), amp():
            rgb = rgb_float(frames.sample(rng).cuda())
            clean = codec.encode_pixels(rgb)
            shifts = [codec.encode_pixels(noisy_pixels(rgb, sigma, generator)) - clean
                      for sigma in PIXEL_SIGMAS]
            energy += torch.stack([shift.square().mean() for shift in shifts]).cpu()
    with guard.burst():
        codec.pixel_noise_sigmas.copy_((energy / 16).sqrt().clamp(0.01, 5))


@torch.no_grad()
def self_test(codec, windows, guard, mirrors=True):
    """RGB8 PSNR and per-channel posterior-mean moments over frozen windows."""
    if windows.ndim != 5 or windows.shape[1:] != (5, 3, 64, 96) or not len(windows):
        raise ValueError("Codec self-test requires a nonempty batch of five RGB8 frames per window")
    totals = torch.zeros((5, CHANNELS), dtype=torch.float64)
    errors = torch.zeros((3, 5), dtype=torch.float64)
    frames = 0
    for batch in windows.split(4):
        for pixels in (batch, batch.flip(-1)) if mirrors else (batch,):
            with guard.burst(), amp():
                rgb = rgb_float(pixels.cuda().flatten(0, 1))
                mean, logvar = codec.posterior(rgb)
                z = (mean - codec.center) / codec.scale
                reconstructed = rgb_float(codec.decode(z))
                error = (reconstructed - rgb).square()
                edge = torch.zeros_like(rgb, dtype=torch.bool)
                edge[..., 1:] |= rgb.diff(dim=-1).abs() >= 0.25
                edge[..., 1:, :] |= rgb.diff(dim=-2).abs() >= 0.25
                errors[0] += error.reshape(-1, 5, 3, 64, 96).sum((0, 2, 3, 4)).cpu()
                errors[1] += (error * edge).reshape(-1, 5, 3, 64, 96).sum((0, 2, 3, 4)).cpu()
                errors[2] += edge.reshape(-1, 5, 3, 64, 96).sum((0, 2, 3, 4)).cpu()
                values = z.transpose(0, 1).flatten(1).double()
                posterior_sd = (0.5 * logvar).exp().transpose(0, 1).flatten(1).double()
                totals += torch.stack([values.pow(i).sum(1) for i in range(1, 5)]
                                      + [posterior_sd.sum(1)]).cpu()
                frames += len(rgb)

    mean, second, third, fourth, posterior_sd = totals / (frames * z.shape[-2] * z.shape[-1])
    variance = (second - mean.square()).clamp_min(0)
    central_fourth = fourth - 4 * mean * third + 6 * mean.square() * second - 3 * mean.pow(4)
    excess = central_fourth / variance.clamp_min(1e-20).square() - 3
    mse = errors[0] / (frames // 5 * 3 * 64 * 96)
    edge_psnr = psnr(errors[1].sum() / errors[2].sum()).item() if errors[2].sum() else None
    return {
        "windows": len(windows), "frames_with_augmentation": frames,
        "reconstruction_psnr": psnr(mse.mean()).item(), "frame_psnr": psnr(mse).tolist(),
        "edge_psnr": edge_psnr, "mean": mean.tolist(), "std": variance.sqrt().tolist(),
        "excess_kurtosis": [float(e) if s > 1e-10 else None for s, e in zip(variance, excess)],
        "posterior_std_raw": posterior_sd.tolist(),
    }


def load_codec(path, manifest):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("kind") != KIND or state["manifest_sha256"] != manifest:
        raise ValueError("Expected a goal v9 codec calibrated on the same native manifest")
    codec = VAE96().eval().requires_grad_(False)
    codec.load_state_dict(state["codec"])
    if (not torch.isfinite(codec.center).all() or not torch.isfinite(codec.scale).all()
            or not (codec.scale > 0).all() or not torch.isfinite(codec.pixel_noise_sigmas).all()
            or not ((codec.pixel_noise_sigmas >= 0.01) & (codec.pixel_noise_sigmas <= 5)).all()):
        raise ValueError("Goal v9 codec is missing valid train-only calibration")
    return codec, state


@torch.no_grad()
def report_media(codec, clip, out, step, guard):
    truth = clip[0][:, 4:]
    predicted = []
    for batch in truth[0].split(BATCH):
        with guard.burst(), amp():
            predicted.append(codec.decode(codec.encode(batch.cuda())).cpu())
    write_media(out, step, truth, torch.cat(predicted)[None])
    # The codec has no actions or temporal predictor. Measure feedback drift
    # by repeatedly re-encoding the same reconstructed frame against its RGB8 source.
    with guard.burst():
        source = truth[:, 0].cuda()
    pixels, drift = source, []
    for _ in range(truth.size(1)):
        with guard.burst(), amp():
            pixels = codec.decode(codec.encode(pixels))
            drift.append((rgb_float(pixels) - rgb_float(source)).square().mean().item())
    return psnr(torch.tensor(drift).mean()).item()


def train(args, ds, heldout, manifest, guard):
    out = args.out
    training = TrainFrames(ds)
    validation = Native96("train", "val", root=ds.root)
    windows, _ = fixed_windows(validation, batch=64)
    clip = frozen_rollout(heldout)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    with guard.burst():
        codec = VAE96().cuda()
        optimizer = torch.optim.AdamW(codec.parameters(), lr=3e-4, fused=True)
    step, best_psnr, best_step, best = 0, -1.0, 0, None
    value, elapsed = 0.0, 0.0
    #  is a budget, not part of the recipe: resuming with a longer budget must be allowed, so it
    # is recorded in config.yaml but excluded from the resume-identity comparison.
    config = {"model": KIND, "manifest_sha256": manifest, "smoke": args.smoke,
              "seed": args.seed, "kl_weight": KL_WEIGHT, "edge_weight": EDGE_WEIGHT}
    if args.resume:
        state = torch.load(out / "latest.pt", map_location="cpu", weights_only=True)
        saved = dict(state["config"])
        saved.pop("steps", None)          # older runs recorded the step budget here
        if saved != config:
            raise ValueError("Codec resume configuration differs: %r vs %r" % (saved, config))
        codec.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["numpy_rng"]
        torch.cuda.set_rng_state(state["cuda_rng"])
        step, best_psnr, best_step, best = state["step"], state["best_psnr"], state["best_step"], state["best"]
        recover(out, step)
    else:
        atomic_text(out / "config.yaml", yaml.safe_dump(config))

    def checkpoint():
        save_checkpoint(out / "latest.pt", {
            "config": config, "step": step, "model": codec.state_dict(), "optimizer": optimizer.state_dict(),
            "numpy_rng": rng.bit_generator.state, "cuda_rng": torch.cuda.get_rng_state(),
            "best": best, "best_step": best_step, "best_psnr": best_psnr,
        })

    def runtime():
        atomic_text(out / "runtime.json", json.dumps({
            "step": step, "ts": time.time(), "total_steps": args.steps,
            "loss": value, "s_per_step": elapsed, "temp": guard.temperature,
            "mem_used_mb": torch.cuda.memory_allocated() // 2**20,
            "mem_reserved_mb": guard.memory()["peak_reserved_mib"],
        }))

    def report():
        nonlocal best_psnr, best_step, best
        scores = self_test(codec, windows, guard, mirrors=False)
        feedback = report_media(codec, clip, out, step, guard)
        metrics = {"step": step, "val_psnr": scores["reconstruction_psnr"],
                   **{f"val_h{i}": score for i, score in enumerate(scores["frame_psnr"][1:], 1)},
                   "rollout_psnr": feedback, "codec_rgb8_feedback_psnr": feedback}
        if metrics["val_psnr"] > best_psnr:
            best_psnr, best_step = metrics["val_psnr"], step
            best = {k: v.detach().cpu().clone() for k, v in codec.state_dict().items()}
        csv_row(out / "metrics.csv", metrics)
        checkpoint()
        runtime()
        print(json.dumps(metrics), flush=True)

    try:
        if not args.resume or best is None:
            report()
        while step < args.steps:
            with guard.burst(), amp():
                start = time.monotonic()
                pixels = rgb_float(training.sample(rng).cuda())
                optimizer.zero_grad(set_to_none=True)
                objective, terms = codec.objective(pixels)
            # Keep the forward and backward in the same admitted update.
                objective.backward()
                torch.nn.utils.clip_grad_norm_(codec.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                value, mse, edge, kl = torch.stack((objective, *terms)).detach().cpu().tolist()
            elapsed = time.monotonic() - start
            step += 1
            csv_row(out / "log.csv", {"step": step, "loss": value, "mse": mse, "edge": edge, "kl": kl,
                                      "s_per_step": elapsed, "temp": guard.temperature})
            if step % REPORT_EVERY == 0 or step == args.steps:
                report()
        guard.check()
    except (BudgetExpired, ThermalStop):
        checkpoint()
        raise

    codec.load_state_dict(best)
    codec.eval()
    calibrate(codec, training, guard)
    export(codec, heldout, out / "codec.pt", manifest, guard, best_step, args.smoke)


def export(codec, heldout, path, manifest, guard, step, smoke):
    windows, _ = fixed_windows(heldout, batch=128)
    report = self_test(codec, windows, guard)
    guard.check()
    save_checkpoint(path, {"kind": KIND, "manifest_sha256": manifest, "codec": codec.state_dict(),
                           "step": step, "self_test": report, "smoke": smoke})
    print(json.dumps({"step": step, "codec": str(path), **report}, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-test", type=Path, metavar="CODEC")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--hours", type=float, default=4)
    parser.add_argument("--seed", type=int, default=808)
    args = parser.parse_args()
    if (args.out is None) == (args.self_test is None):
        parser.error("supply --out to train or --self-test CODEC to evaluate")
    if args.steps is None:
        args.steps = 20 if args.smoke else 25_000
    if args.steps < 1 or not 0 < args.hours <= 4:
        parser.error("use a positive step count and a codec budget of at most four hours")
    try:
        require_cuda()
        ds = Native96(root=args.root)
        heldout = Native96("test", "train", root=ds.root)
        manifest = manifest_digest(ds)
        if args.self_test:
            codec, state = load_codec(args.self_test, manifest)
            with ThermalGuard(None) as guard:
                with guard.burst():
                    codec.cuda()
                windows, _ = fixed_windows(heldout, batch=128)
                report = self_test(codec, windows, guard)
                guard.check()
            print(json.dumps({"step": state["step"], **report}, allow_nan=False), flush=True)
        else:
            check_media()
            with run_lock(args.out, args.resume), ThermalGuard(time.time() + args.hours * 3600) as guard:
                train(args, ds, heldout, manifest, guard)
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"Goal v9 codec: {exc}") from exc


if __name__ == "__main__":
    main()
