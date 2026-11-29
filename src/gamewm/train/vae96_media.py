"""EDM-compatible preview media for the VAE world trainer."""
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from gamewm.train.residual96_eval import ROLLOUT_SEED, write_video

CONTEXTS = 5
HORIZON = 48
SHORT_FRAMES = 12


def media_contexts(root, split):
    from gamewm.train.edm96_train import choose_media_contexts

    config = SimpleNamespace(media_contexts=CONTEXTS, media_start_mode="start", media_mixed="allow")
    contexts = choose_media_contexts(config, root, HORIZON, split=split)
    return list({clip["name"]: clip for clip in contexts}.values())


def read_frames(root, split, clip, *, context):
    start = clip["s0"]
    path = root / "shards" / split / f'{clip["name"]}.npy'
    shard = np.load(path, mmap_mode="r")
    first = start if context else start + 4
    return np.array(shard[first:start + 4 + HORIZON])


def read_preview_batch(root, contexts):
    frames, slots = [], []
    for clip in contexts:
        frames.append(read_frames(root, "test", clip, context=True))
        start = clip["s0"]
        path = root / "actions" / "test" / f'{clip["name"]}.npy'
        actions = np.load(path, mmap_mode="r")
        slots.append(np.array(actions[start - 1:start + 3 + HORIZON], dtype=np.int64))
    return torch.from_numpy(np.stack(frames)).permute(0, 1, 4, 2, 3), torch.from_numpy(np.stack(slots))


def short_frames(frames):
    """Head trim and nearest-neighbor 2× scaling match the EDM short videos."""
    return frames[:SHORT_FRAMES].repeat(2, axis=1).repeat(2, axis=2)


def write_context(out, step, ctx, truth, prediction):
    tag = f"{step:07d}_ctx{ctx}"
    files = {
        "compare": f"compare_step{tag}_3s.mp4",
        "long": f"long_{tag}_3s.mp4",
        "grid": f"step{tag}_3s_grid.png",
        "gt": f"gt_{tag}_3s.mp4",
        "short": f"short_{tag}_{SHORT_FRAMES}f.mp4",
        "short_model": f"short_model_{tag}_{SHORT_FRAMES}f.mp4",
    }
    pair = np.concatenate((truth, prediction), axis=2)
    panels = np.pad(pair, ((0, 0), (12, 0), (0, 0), (0, 0)), constant_values=20)
    for panel in panels:
        for text, x in (("GT", 2), ("MODEL", truth.shape[2] + 2)):
            cv2.putText(panel, text, (x, 9), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
    for key, video in (("compare", panels), ("long", prediction), ("gt", truth),
                       ("short", short_frames(panels)), ("short_model", short_frames(prediction))):
        write_video(out / files[key], video)

    grid = np.concatenate(pair[[0, HORIZON // 3, 2 * HORIZON // 3, HORIZON - 1]], axis=0)
    grid = cv2.resize(grid, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    if not cv2.imwrite(str(out / files["grid"]), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR)):
        raise RuntimeError("Could not write the dashboard frame grid")
    if ctx == 0:
        shutil.copyfile(out / files["compare"], out / f"step_{step:07d}_s0.mp4")
        shutil.copyfile(out / files["grid"], out / f"step_{step:07d}_s0.png")
    return files


def write_dashboard_media(out, step, root, generate):
    root = Path(root)
    preview, training = (media_contexts(root, split) for split in ("test", "train"))
    counts = {"preview": len(preview), "train": len(training)}
    if min(counts.values()) < CONTEXTS:
        print(f"WARNING: Dashboard media found {counts['preview']} preview and {counts['train']} "
              f"training clips out of {CONTEXTS} requested per split.", file=sys.stderr, flush=True)

    if preview:
        frames, slots = read_preview_batch(root, preview)
        prediction = generate(frames, slots)
        truth = frames[:, 4:]
        if prediction.shape != truth.shape or prediction.dtype != torch.uint8:
            raise ValueError("Dashboard predictions must be aligned 48-frame RGB8 clips")
        truth, prediction = (batch.permute(0, 1, 3, 4, 2).cpu().numpy() for batch in (truth, prediction))

    manifest = {
        "policy": {
            "start_mode": "start", "mixed": "allow", "horizon": HORIZON, "contexts": CONTEXTS,
            "run_order": "reserved preview cohort order, else sorted test run names",
            "noise": {"base": ROLLOUT_SEED, "formula": "base + j for each batched denoiser call"},
        },
        "step": step,
        "context_counts": counts,
        "contexts": [],
        "train_contexts": [],
    }
    samples = out / "samples"
    samples.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=".media-", dir=out) as staging:
        tmp = Path(staging)
        for ctx, test_clip in enumerate(preview):
            files = write_context(tmp, step, ctx, truth[ctx], prediction[ctx])
            manifest["contexts"].append({**test_clip, "ctx": ctx, "files": files})
        for ctx, train_clip in enumerate(training):
            train_name = f"train_gt_{step:07d}_ctx{ctx}_3s.mp4"
            write_video(tmp / train_name, read_frames(root, "train", train_clip, context=False))
            manifest["train_contexts"].append({"name": train_clip["name"], "s0": train_clip["s0"],
                                               "file": train_name})
        for file in tmp.iterdir():
            file.replace(samples / file.name)
        index = tmp / "media_manifest.json"
        index.write_text(json.dumps(manifest, indent=1) + "\n")
        index.replace(samples / index.name)
