"""Play the 96×64 latent world model with the EDM-96 controls and overlay."""
import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from gamewm.data.native96 import Native96
from gamewm.models.loader96 import load_vae_net
from gamewm.models.residual96_codec import manifest_digest
from gamewm.models.vae96_world import DEPLOY_EVALUATIONS, EVALUATION_COUNTS
from gamewm.scripts import edm_play
from gamewm.train.residual96_eval import ROLLOUT_SEED, frozen_rollout
from gamewm.train.vae96_eval import rollout

DEFAULT_STEPS = DEPLOY_EVALUATIONS


def sample_frame(net, steps, history, slots, noise_seed, device):
    start = perf_counter()
    obs = torch.from_numpy(np.ascontiguousarray(history)).permute(0, 3, 1, 2)[None].to(device)
    actions = torch.from_numpy(np.asarray(slots, dtype=np.int64))[None].to(device)
    pred = net.next_rgb8(obs, actions, noise_seed, steps)
    rgb = pred[0].permute(1, 2, 0).contiguous().cpu().numpy()
    return rgb, (perf_counter() - start) * 1000


def evaluator_seed(seed, tick):
    return ROLLOUT_SEED + seed + tick


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--root", type=Path, help="data repository (or GAMEWM_ROOT)")
    ap.add_argument("--codec", type=Path, help="trusted codec export (default: ../vae96/codec.pt)")
    ap.add_argument("--checkpoint-sha256", help="trusted SHA-256 of this checkpoint, or use <ckpt>.sha256")
    ap.add_argument("--codec-sha256", help="trusted tensor SHA-256, as an alternative to the codec export")
    ap.add_argument("--clip-file", type=Path)
    ap.add_argument("--actions-file", type=Path)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--split", choices=("train", "test"), default="train")
    ap.add_argument("--keep-seed-actions", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", choices=(*(str(n) for n in EVALUATION_COUNTS), "all"),
                    default=str(DEFAULT_STEPS), help="denoiser evaluations per frame; 7 is historical Heun")
    ap.add_argument("--scale", type=int, default=6)
    ap.add_argument("--fps", type=int, default=edm_play.FPS)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--seconds", type=float, default=3)
    ap.add_argument("--out", type=Path, default=Path("/tmp/vae96_play.mp4"))
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--eval-clip", action="store_true",
                    help="headless: replay the frozen evaluator's seed and GT actions without skipped ticks")
    ap.add_argument("--no-pace", action="store_true")
    ap.add_argument("--report-json", type=Path)
    return ap


def quality_report(net, clip, actions, captured, steps):
    prediction = torch.from_numpy(np.stack(captured)).permute(0, 3, 1, 2)[None]
    truth = clip[:, 4:4 + prediction.size(1)]
    mse = ((prediction.float() - truth.float()) / 255).square().mean((0, 2, 3, 4))
    # Call the evaluator directly to check the same seed, action slots and sampler.
    guard = SimpleNamespace(burst=nullcontext)
    expected = rollout(net.model, net.codec, clip[:, :5], actions[:, :5], guard, evaluations=steps)
    if not torch.equal(prediction[:, :1], expected):
        raise RuntimeError("Player first RGB8 frame differs from the evaluator")
    return {
        "first_frame_matches_evaluator": True,
        "rollout_psnr_db": -10 * torch.log10(mse.mean().clamp_min(1e-12)).item(),
        "last_second_psnr_db": -10 * torch.log10(mse[-16:].mean().clamp_min(1e-12)).item(),
    }


def main(argv=None):
    ap = parser()
    args = ap.parse_args(argv)
    all_steps = args.steps == "all"
    if (all_steps or args.eval_clip or args.measure or args.no_pace) and not args.headless:
        ap.error("--steps all, --eval-clip, --measure and --no-pace require --headless")
    if args.scale < 1 or args.start < 0 or not 1 <= args.fps <= edm_play.FPS or not 0 < args.seconds < float("inf"):
        ap.error("positive scale and seconds, nonnegative start and FPS between 1 and 16 required")
    replay = all_steps or args.eval_clip
    if replay and (args.clip_file or args.seed != 0 or args.fps != edm_play.FPS or args.seconds > 3):
        ap.error("evaluator replay uses the frozen clip, seed 0 and at most 3 seconds at 16 Hz")

    dataset = Native96("test" if replay else args.split, "train", root=args.root)
    manifest = manifest_digest(dataset)
    device = torch.device("cuda")
    net = load_vae_net(args.ckpt, device, manifest=manifest, codec_path=args.codec,
                       expected_checkpoint_sha=args.checkpoint_sha256, expected_codec_sha=args.codec_sha256)
    torch.cuda.reset_peak_memory_stats(device)
    print(f"[vae96_play] loaded {args.ckpt} @ {net.step} · checkpoint {net.checkpoint_sha256} · "
          f"codec {net.codec_sha256}", flush=True)
    if replay:
        clip, actions, meta = frozen_rollout(dataset)
        seed_frames = clip[0, :4].permute(0, 2, 3, 1).numpy()
        seed_actions = actions[0, :5].numpy()
    elif args.clip_file:
        seed_frames, seed_actions, meta = edm_play.seed_from_clip(args.clip_file, args.start, args.actions_file)
    else:
        seed_frames, seed_actions, meta = edm_play.seed_from_dataset(dataset.root, args.split, args.seed)
    if seed_frames.shape != (4, 64, 96, 3) or seed_frames.dtype != np.uint8:
        raise ValueError("Seed must contain four 96×64 RGB8 frames")
    if seed_actions.shape != (5,) or not ((0 <= seed_actions) & (seed_actions < 12)).all():
        raise ValueError("Seed must contain five action IDs in [0, 11]")
    if meta.get("warning"):
        print(f"[vae96_play] {meta['warning']}", flush=True)
    seed_args = {"checkpoint_name": args.ckpt.stem, "checkpoint_step": net.step,
                 "device": device, "seed": args.seed, "scale": args.scale, "fps": args.fps,
                 "sample": sample_frame, "seed_for_tick": evaluator_seed,
                 "neutralize_seed_actions": not (args.keep_seed_actions or replay)}
    results = {}
    for steps in (EVALUATION_COUNTS if all_steps else (int(args.steps),)):
        if args.headless:
            path = args.out.with_name(f"{args.out.stem}-{steps}{args.out.suffix}") if all_steps else args.out
            captured = [] if replay else None
            result = edm_play.run_headless(net, steps, seed_frames, seed_actions, path, steps=steps,
                                           seconds=args.seconds, measure=args.measure,
                                           pace=not (replay or args.no_pace),
                                           actions=actions[0, 4:].numpy() if replay else None,
                                           capture=captured, **seed_args)
            if replay:
                result.update(quality_report(net, clip, actions, captured, steps))
        else:
            result = edm_play.run_interactive(net, steps, seed_frames, seed_actions, steps=steps,
                                              title="VAE96", **seed_args)
        results[steps] = result
    report = {
        "checkpoint": str(args.ckpt), "step": net.step, "checkpoint_sha256": net.checkpoint_sha256,
        "checkpoint_hash_verified": net.checkpoint_hash_verified, "codec_sha256": net.codec_sha256,
        "seed_meta": meta, "schedules": results,
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20,
    }
    print(json.dumps(report, indent=2), flush=True)
    if args.report_json:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as exc:
        raise SystemExit(f"VAE96 demo: {exc}") from exc
