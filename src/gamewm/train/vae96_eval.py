"""Goal v9 matched RGB-noise and training-native latent-noise probes."""
import numpy as np
import torch

from gamewm.models.residual96_codec import rgb_float
from gamewm.models.vae96 import PIXEL_SIGMAS
from gamewm.models.vae96_world import encode_frames, loss, model_compute, next_frame
from gamewm.train.residual96_eval import EVAL_SEED, psnr, rollout as rgb_rollout, write_media
from gamewm.train.vae96_codec_train import noisy_pixels


def rollout(model, codec, frames, actions, guard, resets=()):
    return rgb_rollout(model, codec, frames, actions, guard, resets, sampler=next_frame)


@torch.no_grad()
def evaluate(model, codec, windows, clip, out, step, guard):
    with guard.burst():
        video, actions = (t.cuda() for t in windows)
        encoded = encode_frames(codec, video)
        context, clean = encoded[:, :4], encoded[:, 4]
        gen = torch.Generator(device=clean.device).manual_seed(EVAL_SEED)
        val_loss = loss(model, context, clean, actions, gen).item()
        context = context.flatten(1, 2)
        target = rgb_float(video[:, 4])
        matched_scores, native_scores = [], []
        sdpa, amp = model_compute()
        with sdpa, amp:
            for i, sigma in enumerate(PIXEL_SIGMAS):
                gen.manual_seed(EVAL_SEED + i + 1)
                encoded_noisy = codec.encode_pixels(noisy_pixels(target, sigma, gen))
                latent_sigma = codec.pixel_noise_sigmas[i].expand(len(clean))
                matched = model.denoise(context, encoded_noisy, actions, latent_sigma)
                matched_scores.append(psnr((rgb_float(codec.decode(matched)) - target).square().mean()))

                gen.manual_seed(EVAL_SEED + 100 + i)
                noisy = clean + sigma * torch.randn(clean.shape, device=clean.device, generator=gen)
                native = model.denoise(context, noisy, actions, clean.new_full((len(clean),), sigma))
                native_scores.append(psnr((rgb_float(codec.decode(native)) - target).square().mean()))
        matched_scores, native_scores = torch.stack(matched_scores).tolist(), torch.stack(native_scores).tolist()
    frames, slots, _ = clip
    generated = rollout(model, codec, frames, slots, guard)
    truth = frames[:, 4:]
    write_media(out, step, truth, generated)
    errors = (rgb_float(generated) - rgb_float(truth)).square().mean((0, 2, 3, 4))
    return {
        "step": step, "val_loss": val_loss, "val_psnr": np.mean(matched_scores).item(),
        **{f"val_h{i}": score for i, score in enumerate(matched_scores, 1)},
        "native_psnr": np.mean(native_scores).item(),
        **{f"native_h{i}": score for i, score in enumerate(native_scores, 1)},
        "rollout_psnr": psnr(errors.mean()).item(),
        **{f"rollout_h{i}_psnr": psnr(errors[i - 1]).item() for i in (1, 2, 3, 4, 5, 16, 32, 48)},
    }
