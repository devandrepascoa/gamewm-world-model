"""Compare VAE96 deployment and archived U-Nets on the same Native96 rollouts."""
import argparse
import hashlib
from pathlib import Path

import torch

from gamewm.data.native96 import Native96
from gamewm.models import edm96
from gamewm.models.loader96 import load_vae_net
from gamewm.models.residual96_codec import manifest_digest, rgb8
from gamewm.models.vae96_world import DEPLOY_EVALUATIONS
from gamewm.scripts.edm_play import load_checkpoint_model
from gamewm.scripts.vae96_feedback_check import fixed_clips
from gamewm.train.residual96_eval import ROLLOUT_SEED, frozen_rollout, rollout as rgb_rollout
from gamewm.train.residual96_runtime import RunMonitor, atomic_json
from gamewm.train.vae96_eval import ROLLOUT_HORIZONS, reconstruct_clip, rollout, rollout_scores


def matched_clips(dataset):
    reference, reference_actions, primary = frozen_rollout(dataset)
    frames, actions, clips = fixed_clips(dataset)
    primary = {key: primary[key] for key in ("run", "start")}
    others = [i for i, clip in enumerate(clips) if clip["run"] != primary["run"]][:7]
    return (torch.cat((reference, frames[others, :52])),
            torch.cat((reference_actions, actions[others, :52])),
            [primary, *(clips[i] for i in others)])


def unet_next(model, sampler, history, slots, generator):
    fitted = edm96.sample_next_frame(model, sampler, edm96.from_uint8(history), slots,
                                     noise_seed=generator.initial_seed())
    # The U-Net sampler already quantized its float output. Recover those bytes
    # without a second truncating conversion.
    return rgb8(fitted)


def metric_table(prediction, truth, ceiling):
    raw, codec_score, dynamics, _ = rollout_scores(prediction, truth, ceiling)
    labels = ("pooled_1_48", *(f"h{i}" for i in ROLLOUT_HORIZONS))
    return {label: {"raw_psnr_db": r, "codec_ceiling_psnr_db": c, "codec_relative_psnr_db": d}
            for label, r, c, d in zip(labels, raw, codec_score, dynamics)}


def per_clip(run, frames, actions):
    predictions = []
    for i, (clip, slots) in enumerate(zip(frames.split(1), actions.split(1)), 1):
        predictions.append(run(clip, slots))
        print(f"Rolled clip {i}/{len(frames)}", flush=True)
    return torch.cat(predictions)


def checkpoint_id(path):
    return str(path.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--codec", type=Path, required=True)
    parser.add_argument("--unet", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ids = [checkpoint_id(path) for path in args.unet]
    if len(ids) != len(set(ids)):
        parser.error("Pass each archived U-Net checkpoint only once")
    dataset = Native96("test", "train", root=args.root)
    frames, actions, clips = matched_clips(dataset)
    manifest = manifest_digest(dataset)
    net = load_vae_net(args.ckpt, "cuda", manifest=manifest, codec_path=args.codec)
    truth = frames[:, 4:]
    result = {
        "manifest_sha256": manifest, "codec_sha256": net.codec_sha256,
        "clips": clips, "seed_rule": f"{ROLLOUT_SEED} + zero-based horizon independently per clip",
        "sample_size": len(clips), "frames_per_clip": truth.size(1), "models": {},
    }
    with RunMonitor(None) as guard:
        ceiling = torch.cat([reconstruct_clip(net.codec, clip, guard) for clip in truth.split(1)])
        pred = per_clip(lambda clip, slots: rollout(net.model, net.codec, clip, slots, guard), frames, actions)
        result["models"]["vae96"] = {
            "step": net.step, "sha256": net.checkpoint_sha256, "evaluations": DEPLOY_EVALUATIONS,
            "scores": metric_table(pred, truth, ceiling),
        }
        del net
        for label, path in zip(ids, args.unet):
            model, meta = load_checkpoint_model(path, device="cuda")
            sampler = edm96.build_sampler(model, steps=3)
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            pred = per_clip(
                lambda clip, slots: rgb_rollout(model, sampler, clip, slots, guard, sampler=unet_next),
                frames, actions,
            )
            result["models"][label] = {
                "step": meta["step"], "sha256": digest, "evaluations": 3,
                "training_manifest_sha256": meta["config"].get("data", {}).get("manifest_sha256"),
                "scores": metric_table(pred, truth, ceiling),
            }
            del model, sampler
    atomic_json(args.out, result)
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
