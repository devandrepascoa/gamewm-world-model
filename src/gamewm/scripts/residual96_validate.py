"""Score goal v8 and its U-Net reference on the same frozen RGB inputs and actions."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from gamewm.data.native96 import Native96
from gamewm.models.residual96_codec import rgb8, rgb_float
from gamewm.models.residual96_world import load_world
from gamewm.train.residual96_eval import (
    EVAL_SEED, PIXEL_SIGMAS, ROLLOUT_SEED, check_media, evaluate, fixed_windows, frozen_rollout,
    psnr, rollout, write_media,
)
from gamewm.train.residual96_runtime import ThermalGuard, atomic_json

DENOISE_FLOOR = 35.13
ROLLOUT_FLOOR = (34.5, 33.5, 31.7, 25.2, 23.1)


@torch.no_grad()
def reference_metrics(path, windows, clip, out, guard):
    from gamewm.models import edm96
    from gamewm.scripts.edm96_eval import load_model

    with guard.burst():
        model, step = load_model(path, torch.device("cuda"))
        sampler = edm96.build_sampler(model, steps=3)
        frames, slots = (tensor.cuda() for tensor in windows)
        frames = rgb_float(frames)
        target = frames[:, 4]
        context = frames[:, :4].flatten(1, 2)
        scores = []
        for i, sigma in enumerate(PIXEL_SIGMAS):
            with torch.random.fork_rng(devices=[0]):
                torch.manual_seed(EVAL_SEED + i + 1)
                s = target.new_full((len(target),), sigma)
                noisy = model.apply_noise(target, s, model.cfg.sigma_offset_noise)
                fitted = model.denoise(noisy, s, context, slots)
                scores.append(psnr((fitted - target).square().mean()).item())
    frames, slots, _ = clip
    frames, slots = frames.cuda(), slots.cuda()
    history = rgb_float(frames[:, :4])
    generated = []
    for i in range(frames.size(1) - 4):
        with guard.burst():
            prediction = edm96.sample_next_frame(model, sampler, history, slots[:, i:i + 5],
                                                 noise_seed=ROLLOUT_SEED + i)
            history = torch.cat((history[:, 1:], prediction[:, None]), dim=1)
            generated.append(rgb8(prediction))
    generated = torch.stack(generated, dim=1).cpu()
    truth = frames[:, 4:].cpu()
    write_media(out, step, truth, generated)
    errors = (rgb_float(truth) - rgb_float(generated)).square().mean((0, 2, 3, 4))
    return {"step": step, "val_psnr": float(np.mean(scores)),
            **{f"val_h{i}": score for i, score in enumerate(scores, 1)},
            **{f"rollout_h{i}_psnr": psnr(errors[i - 1]).item() for i in range(1, 6)}}


def band_errors(pred, truth):
    error = (rgb_float(pred) - rgb_float(truth)).square().mean((0, 2, 3, 4))
    return {"late_3s_mse": error[32:48].mean().item(),
            "late_5s_mse": error[64:80].mean().item()}


def stability(model, codec, clip, guard, control):
    frames, actions, _ = clip
    truth = frames[:, 4:]
    free = band_errors(rollout(model, codec, frames, actions, guard), truth)
    reset = band_errors(rollout(model, codec, frames, actions, guard, resets=(32, 64)), truth)
    ratios = {name: free[name] / max(reset[name], 1e-12) for name in free}
    result = {"free": free, "reset": reset, "free_over_reset": ratios,
              "late_3s_threshold_met": free["late_3s_mse"] <= 0.088,
              "reset_thresholds_met": all(ratio <= 1.5 for ratio in ratios.values())}
    if control:
        control_model, control_codec, control_step = load_world(control)
        control_error = band_errors(rollout(control_model, control_codec, frames, actions, guard), truth)
        result.update({"gt_history_control_step": control_step, "gt_history_control_free": control_error,
                       "late_5s_threshold_met": free["late_5s_mse"] <= 0.8 * control_error["late_5s_mse"]})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="prior EDM U-Net checkpoint")
    parser.add_argument("--gt-history-control", type=Path, help="matched GT-context-trained v8 control")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        model, codec, step = load_world(args.ckpt)
        check_media()
        args.out.mkdir(parents=True, exist_ok=True)
        with ThermalGuard(None) as guard:
            validation = Native96("train", "val", root=args.root)
            test = Native96("test", "train", root=args.root)
            windows, long = fixed_windows(validation), frozen_rollout(test, length=84)
            clip = (long[0][:, :52], long[1][:, :52], long[2])
            scores = evaluate(model, codec, windows, clip, args.out, step, guard)
            report = {"frozen_clip": clip[2], "eval_seed": EVAL_SEED, "rollout_seed": ROLLOUT_SEED,
                      "v8": scores, "stability": stability(model, codec, long, guard, args.gt_history_control),
                      "published_denoise_floor_met": scores["val_psnr"] >= DENOISE_FLOOR,
                      "published_rollout_floors_met": all(scores[f"rollout_h{i}_psnr"] >= floor
                                                          for i, floor in enumerate(ROLLOUT_FLOOR, 1))}
            if args.reference:
                ref_dir = args.out / "reference"
                ref_dir.mkdir(exist_ok=True)
                ref = reference_metrics(args.reference, windows, clip, ref_dir, guard)
                paired_metrics = ("val_psnr", *(f"rollout_h{i}_psnr" for i in range(1, 6)))
                report.update({"reference": ref,
                               "paired_deltas_db": {key: scores[key] - ref[key] for key in paired_metrics}})
            guard.check()
            atomic_json(args.out / "quality.json", report)
            print(json.dumps(report, indent=2), flush=True)
    except (RuntimeError, OSError, ValueError) as exc:
        raise SystemExit(f"Goal v8: {exc}") from exc


if __name__ == "__main__":
    main()
