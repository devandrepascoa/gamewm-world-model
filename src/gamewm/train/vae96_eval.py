"""Matched RGB-noise and native latent-noise probes with a codec reference."""
from functools import partial
import math

import torch

from gamewm.models.residual96_codec import rgb_float
from gamewm.models.vae96 import PIXEL_SIGMAS
from gamewm.models.vae96_world import (
    DEPLOY_EVALUATIONS, HEUN_EVALUATIONS, encode_frames, loss, model_compute, next_frame,
)
from gamewm.train.residual96_eval import EVAL_SEED, psnr, rollout as rgb_rollout
from gamewm.train.vae96_codec_train import noisy_pixels
from gamewm.train.vae96_media import write_dashboard_media

DENOISE_DYNAMICS_FLOOR = 35.13
ROLLOUT_DYNAMICS_FLOORS = (34.5, 33.5, 31.7, 25.2, 23.1)
ROLLOUT_HORIZONS = (1, 2, 3, 4, 5, 16, 32, 48)
MSE_FLOOR = 1e-12


def error_components(prediction, truth, ceiling, dims):
    """MSE in [-1, 1] RGB against raw truth, through the codec, and within codec space."""
    pred, truth, ceiling = map(rgb_float, (prediction, truth, ceiling))
    return torch.stack(((pred - truth).square().mean(dims),
                        (ceiling - truth).square().mean(dims),
                        (pred - ceiling).square().mean(dims)))


def scores_from_errors(errors):
    raw, codec, dynamics = errors.double()
    if not (torch.isfinite(errors).all() & (errors >= 0).all()).item():
        raise ValueError("Invalid MSE in VAE evaluation")
    relative = (10 / math.log(10)) * torch.log1p(dynamics / codec.clamp_min(MSE_FLOOR))
    return torch.stack((psnr(raw), psnr(codec), psnr(dynamics), relative))


def passes_metric(metrics, name, floor):
    value = metrics.get(name, math.nan)
    return math.isfinite(value) and value >= floor


def rollout_gate(metrics, prefix):
    return int(all(
        passes_metric(metrics, f"{prefix}_dynamics_h{i}_psnr", floor)
        for i, floor in enumerate(ROLLOUT_DYNAMICS_FLOORS, 1)
    ))


def dynamics_gates(metrics):
    return {
        "val_dynamics_gate_pass": int(passes_metric(metrics, "val_dynamics_psnr", DENOISE_DYNAMICS_FLOOR)),
        "rollout_dynamics_gate_pass": rollout_gate(metrics, "rollout"),
    }


def rollout(model, codec, frames, actions, guard, resets=(), *, evaluations=DEPLOY_EVALUATIONS):
    return rgb_rollout(model, codec, frames, actions, guard, resets,
                       sampler=partial(next_frame, check_finite=True, evaluations=evaluations))


def rollout_scores(prediction, truth, ceiling):
    errors = error_components(prediction, truth, ceiling, (0, 2, 3, 4))
    horizons = [i - 1 for i in ROLLOUT_HORIZONS]
    return scores_from_errors(torch.cat((errors.mean(1, keepdim=True), errors[:, horizons]), dim=1)).tolist()


def prefixed_rollout(prefix, scores):
    raw, _, dynamics, headroom = scores
    metrics = {}
    for label, unit, values in (("", "psnr", raw), ("_dynamics", "psnr", dynamics),
                                ("_headroom", "db", headroom)):
        base = prefix + label
        metrics[f"{base}_{unit}"] = values[0]
        metrics.update({f"{base}_h{i}_{unit}": value for i, value in zip(ROLLOUT_HORIZONS, values[1:])})
    metrics[f"{prefix}_dynamics_gate_pass"] = rollout_gate(metrics, prefix)
    return metrics


def reconstruct_clip(codec, truth, guard):
    parts = []
    for chunk in truth.split(16, dim=1):
        with guard.burst():
            encoded = encode_frames(codec, chunk.cuda())
            _, amp = model_compute()
            with amp:
                parts.append(codec.decode(encoded.flatten(0, 1), check_finite=True)
                             .unflatten(0, chunk.shape[:2]).cpu())
    return torch.cat(parts, dim=1)


@torch.no_grad()
def evaluate(model, codec, windows, clip, out, step, guard):
    with guard.burst():
        video, actions = (t.cuda() for t in windows)
        encoded = encode_frames(codec, video)
        context, clean = encoded[:, :4], encoded[:, 4]
        gen = torch.Generator(device=clean.device).manual_seed(EVAL_SEED)
        val_loss = loss(model, context, clean, actions, gen).item()
        if not math.isfinite(val_loss):
            raise ValueError("Non-finite VAE validation loss")
        context = context.flatten(1, 2)
        truth = video[:, 4]
        target = rgb_float(truth)
        matched_errors, native_errors = [], []
        sdpa, amp = model_compute()
        with sdpa, amp:
            ceiling = codec.decode(clean, check_finite=True)
            for i, sigma in enumerate(PIXEL_SIGMAS):
                gen.manual_seed(EVAL_SEED + i + 1)
                encoded_noisy = codec.encode_pixels(noisy_pixels(target, sigma, gen))
                latent_sigma = codec.pixel_noise_sigmas[i].expand(len(clean))
                matched = model.denoise(context, encoded_noisy, actions, latent_sigma)
                matched_errors.append(error_components(codec.decode(matched, check_finite=True),
                                                       truth, ceiling, (0, 1, 2, 3)))

                gen.manual_seed(EVAL_SEED + 100 + i)
                noisy = clean + sigma * torch.randn(clean.shape, device=clean.device, generator=gen)
                native = model.denoise(context, noisy, actions, clean.new_full((len(clean),), sigma))
                native_errors.append(error_components(codec.decode(native, check_finite=True),
                                                      truth, ceiling, (0, 1, 2, 3)))
        matched = scores_from_errors(torch.stack(matched_errors, dim=1)).cpu()
        native = scores_from_errors(torch.stack(native_errors, dim=1)).cpu()

    frames, slots, clip_info = clip
    truth = frames[:, 4:]
    rollout_ceiling = reconstruct_clip(codec, truth, guard)
    deployed = rollout(model, codec, frames, slots, guard)
    legacy = rollout(model, codec, frames, slots, guard, evaluations=HEUN_EVALUATIONS)
    deploy_scores = rollout_scores(deployed, truth, rollout_ceiling)
    heun_scores = rollout_scores(legacy, truth, rollout_ceiling)
    raw, codec_score, dynamics, headroom = heun_scores
    write_dashboard_media(out, step, clip_info["data_root"],
                          lambda frames, slots: rollout(model, codec, frames, slots, guard))
    metrics = {
        "step": step, "val_loss": val_loss, "val_psnr": matched[0].mean().item(),
        **{f"val_h{i}": score for i, score in enumerate(matched[0].tolist(), 1)},
        "native_psnr": native[0].mean().item(),
        **{f"native_h{i}": score for i, score in enumerate(native[0].tolist(), 1)},
        "rollout_psnr": raw[0],
        **{f"rollout_h{i}_psnr": score for i, score in zip(ROLLOUT_HORIZONS, raw[1:])},
        "val_codec_ceiling_psnr": matched[1, 0].item(),
        "val_dynamics_psnr": matched[2].mean().item(),
        **{f"val_dynamics_h{i}": score for i, score in enumerate(matched[2].tolist(), 1)},
        "val_headroom_db": matched[3].mean().item(),
        "native_dynamics_psnr": native[2].mean().item(),
        **{f"native_dynamics_h{i}": score for i, score in enumerate(native[2].tolist(), 1)},
        "native_headroom_db": native[3].mean().item(),
        "rollout_codec_ceiling_psnr": codec_score[0],
        **{f"rollout_codec_ceiling_h{i}_psnr": score for i, score in zip(ROLLOUT_HORIZONS, codec_score[1:])},
        "rollout_dynamics_psnr": dynamics[0],
        **{f"rollout_dynamics_h{i}_psnr": score for i, score in zip(ROLLOUT_HORIZONS, dynamics[1:])},
        "rollout_headroom_db": headroom[0],
        **{f"rollout_headroom_h{i}_db": score for i, score in zip(ROLLOUT_HORIZONS, headroom[1:])},
    }
    # Preserve legacy values and column order. Deployment is the primary gate and media path.
    return {
        **metrics, **dynamics_gates(metrics),
        "rollout_deploy_evaluations": DEPLOY_EVALUATIONS,
        **prefixed_rollout("rollout_deploy", deploy_scores),
        "rollout_heun_evaluations": HEUN_EVALUATIONS,
        **prefixed_rollout("rollout_heun", heun_scores),
    }
