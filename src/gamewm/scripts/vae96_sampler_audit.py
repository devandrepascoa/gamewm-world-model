"""Trace Heun against clean-plus-noise latent probes on the frozen Native96 clip."""
import argparse
from pathlib import Path

import torch

from gamewm.data.native96 import Native96
from gamewm.models.loader96 import load_vae_net
from gamewm.models.residual96_codec import manifest_digest
from gamewm.models.vae96_world import SHAPE, SIGMAS, encode_frames, integrate_frame, model_compute
from gamewm.train.residual96_eval import ROLLOUT_SEED, frozen_rollout
from gamewm.train.residual96_runtime import atomic_json


@torch.no_grad()
def audit(model, codec, frames, actions, batch_size=4):
    """Use identical real context and Gaussian epsilon for each paired target probe."""
    if len(frames) != 1 or batch_size < 1:
        raise ValueError("Sampler audit needs one frozen clip and a positive batch size")
    frames, actions = frames.cuda(), actions.cuda()
    targets = frames.size(1) - 4
    nodes = SIGMAS[:-1]
    trace_mse = []
    direct_mse = []
    device = frames.device
    generator = torch.Generator(device=device)
    for start in range(0, targets, batch_size):
        ticks = range(start, min(start + batch_size, targets))
        windows = torch.cat([frames[:, t:t + 5] for t in ticks])
        slots = torch.cat([actions[:, t:t + 5] for t in ticks])
        encoded = encode_frames(codec, windows)
        context = encoded[:, :4].flatten(1, 2)
        truth = encoded[:, 4]
        epsilon = torch.cat([torch.randn((1, *SHAPE), device=device,
                                         generator=generator.manual_seed(ROLLOUT_SEED + t)) for t in ticks])
        trace = []

        def predict(x, sigma):
            return model.denoise(context, x, slots, x.new_full((len(x),), sigma))

        def denoise(x, sigma):
            out = predict(x, sigma)
            trace.append((sigma, (out - truth).square().mean()))
            return out

        sdpa, amp = model_compute()
        with sdpa, amp:
            integrate_frame(denoise, SIGMAS[0] * epsilon, 7)
            direct = [(predict(truth + sigma * epsilon, sigma) - truth).square().mean() for sigma in nodes]
        # For each positive node after initialization, the first visit uses
        # the Euler predictor and the second visit starts from the Heun state.
        trace_mse.append(torch.stack([mse for _, mse in trace]).cpu() * len(ticks))
        direct_mse.append(torch.stack(direct).cpu() * len(ticks))
    sampler_psnr = -10 * (torch.stack(trace_mse).sum(0) / targets).clamp_min(1e-12).log10()
    direct_psnr = -10 * (torch.stack(direct_mse).sum(0) / targets).clamp_min(1e-12).log10()
    return [{
        "sigma": sigma, "heun_path_latent_psnr": sampler_psnr[2 * i].item(),
        "euler_predictor_latent_psnr": sampler_psnr[2 * i - 1].item() if i else None,
        "clean_plus_noise_latent_psnr": direct_psnr[i].item(),
    } for i, sigma in enumerate(nodes)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--codec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    dataset = Native96("test", "train", root=args.root)
    frames, actions, clip = frozen_rollout(dataset)
    net = load_vae_net(args.ckpt, "cuda", manifest=manifest_digest(dataset), codec_path=args.codec)
    result = {
        "step": net.step, "checkpoint_sha256": net.checkpoint_sha256, "codec_sha256": net.codec_sha256,
        "clip": clip, "targets": frames.size(1) - 4, "seed": ROLLOUT_SEED,
        "latent_psnr_peak": 1.0,
        "nodes": audit(net.model, net.codec, frames, actions),
    }
    atomic_json(args.out, result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
