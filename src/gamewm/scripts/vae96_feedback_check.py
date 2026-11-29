"""Score the feedback ablation on fixed paired 5-second test rollouts."""
import argparse
from pathlib import Path

import numpy as np
import torch

from gamewm.data.native96 import Native96
from gamewm.models.residual96_codec import manifest_digest
from gamewm.models.vae96_world import restore_world
from gamewm.train.residual96_eval import ROLLOUT_SEED, psnr
from gamewm.train.residual96_runtime import RunMonitor, atomic_json
from gamewm.train.vae96_eval import error_components, reconstruct_clip, rollout

CLIP_SEED = 7319
LENGTH = 84
COUNT = 8
BANDS = {"late_3s": (32, 48), "late_5s": (64, 80)}


def fixed_clips(dataset):
    rng = np.random.default_rng(CLIP_SEED)
    frames, slots, clips = [], [], []
    for run in rng.permutation(len(dataset.names)):
        shard = dataset.shard(run)
        for start in rng.permutation(np.arange(1, len(shard) - LENGTH + 1)):
            if all(dataset.is_eligible(run, start + offset, 5)
                   for offset in (*range(0, LENGTH - 4, 4), LENGTH - 5)):
                frames.append(shard[start:start + LENGTH])
                slots.append(dataset.actions(run)[start - 1:start + LENGTH - 1])
                clips.append({"run": dataset.names[run], "start": int(start)})
                break
        if len(clips) == COUNT:
            return (torch.from_numpy(np.stack(frames)).permute(0, 1, 4, 2, 3),
                    torch.from_numpy(np.stack(slots)), clips)
    raise ValueError(f"Need {COUNT} distinct test runs with eligible {LENGTH}-frame clips, found {len(clips)}")


@torch.no_grad()
def score(model, codec, frames, slots, guard):
    truth = frames[:, 4:]
    ceiling = reconstruct_clip(codec, truth, guard)
    free = rollout(model, codec, frames, slots, guard)
    reset = rollout(model, codec, frames, slots, guard, resets=(32, 64))
    free_error = error_components(free, truth, ceiling, (0, 2, 3, 4))[2]
    reset_error = error_components(reset, truth, ceiling, (0, 2, 3, 4))[2]
    return {
        "h1_psnr": psnr(free_error[0]).item(),
        **{name: {"free_mse": free_error[lo:hi].mean().item(),
                  "reset_mse": reset_error[lo:hi].mean().item()} for name, (lo, hi) in BANDS.items()},
    }


def mse_ratio(candidate, baseline):
    if baseline == 0:
        return 1.0 if candidate == 0 else None
    return candidate / baseline


def compare(feedback, control):
    h1_delta = feedback["h1_psnr"] - control["h1_psnr"]
    bands = {name: {
        kind + "_ratio": mse_ratio(feedback[name][kind + "_mse"], control[name][kind + "_mse"])
        for kind in ("free", "reset")
    } for name in BANDS}
    passes = (
        feedback["h1_psnr"] >= control["h1_psnr"] - 0.3
        and all(
            free is not None and free <= .90 and reset is not None and .95 <= reset <= 1.05
            for free, reset in ((band["free_ratio"], band["reset_ratio"]) for band in bands.values())
        )
    )
    return {"h1_delta_db": h1_delta, **bands, "passes_rollout_screen": passes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feedback", required=True, type=Path)
    parser.add_argument("--control", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    dataset = Native96("test", "train", root=args.root)
    frames, slots, clips = fixed_clips(dataset)
    manifest = manifest_digest(dataset)
    result = {"clips": clips, "clip_seed": CLIP_SEED, "rollout_seed": ROLLOUT_SEED}
    codec_state = None
    with RunMonitor(None) as guard:
        for label, path, fraction in (("feedback", args.feedback, 1.0), ("control", args.control, 0.0)):
            state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            if (state["manifest_sha256"] != manifest or state["feedback_frac"] != fraction
                    or state["gt_history_only"]):
                raise ValueError(f"{label} checkpoint has the wrong manifest or feedback recipe")
            if codec_state is None:
                codec_state = state["codec"]
            elif codec_state.keys() != state["codec"].keys() or not all(
                torch.equal(tensor, state["codec"][name]) for name, tensor in codec_state.items()
            ):
                raise ValueError("Feedback and control must share the same codec")
            model, codec, step = restore_world(state)
            result[label] = {"step": step, **score(model, codec, frames, slots, guard)}
            del model, codec, state
    result.update(compare(result["feedback"], result["control"]))
    atomic_json(args.out, result)
    print(f"Wrote {args.out} (rollout screen passed: {result['passes_rollout_screen']})", flush=True)


if __name__ == "__main__":
    main()
