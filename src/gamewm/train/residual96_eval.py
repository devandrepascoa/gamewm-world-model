"""Fixed goal-v8 metrics and dashboard media."""
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch

from gamewm.models.residual96_codec import rgb8, rgb_float
from gamewm.models.residual96_world import loss, model_compute, next_frame

EVAL_SEED = 7919
PIXEL_SIGMAS = (0.05, 0.2, 0.5, 1.0)
ROLLOUT_SEED = 1234


def fixed_windows(dataset, batch=8):
    clip = dataset.sample_clip(batch, np.random.default_rng(EVAL_SEED), length=5)
    return rgb8(torch.from_numpy(clip.frames)), torch.from_numpy(clip.act)


def frozen_rollout(dataset, length=52):
    """Use a fixed eligible test clip, with every destination action present."""
    rng = np.random.default_rng(7319)
    offsets = (*range(0, length - 4, 4), length - 5)
    for run in rng.permutation(len(dataset.names)):
        shard = dataset.shard(run)
        for start in rng.permutation(np.arange(1, len(shard) - length + 1)):
            if all(dataset.is_eligible(run, start + offset, 5) for offset in offsets):
                frames = torch.from_numpy(np.array(shard[start:start + length])).permute(0, 3, 1, 2)
                slots = torch.from_numpy(dataset.actions(run)[start - 1:start + length - 1].copy())
                return frames[None], slots[None], {"run": dataset.names[run], "start": int(start),
                                                  "data_root": str(dataset.data.resolve())}
    raise RuntimeError(f"No eligible {length}-frame frozen rollout in {dataset.split}/{dataset.which}")


def check_media():
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None or "libx264 " not in subprocess.check_output([ffmpeg, "-hide_banner", "-encoders"],
                                                                  text=True):
        raise RuntimeError("Goal v8 dashboard requires ffmpeg with libx264")


def write_video(path, frames):
    _, height, width, _ = frames.shape
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-framerate", "16", "-i", "pipe:0",
        "-an", "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
    ], input=np.ascontiguousarray(frames).tobytes(), check=True)


def write_media(out, step, truth, prediction):
    samples = out / "samples"
    samples.mkdir(exist_ok=True)
    tag = f"{step:07d}_ctx0"
    gt, pred = (t[0].permute(0, 2, 3, 1).numpy() for t in (truth, prediction))
    if len(gt) != 48 or gt.shape != pred.shape:
        raise ValueError("Dashboard media requires 48 aligned RGB8 frames")
    panels = np.zeros((48, 80, 192, 3), dtype=np.uint8)
    panels[:, 16:] = np.concatenate((gt, pred), axis=2)
    for panel in panels:
        for label, x in (("GT", 3), ("MODEL", 99)):
            cv2.putText(panel, label, (x, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    with TemporaryDirectory(prefix=".media-", dir=out) as staging:
        tmp = Path(staging)
        write_video(tmp / f"long_{tag}_3s.mp4", pred)
        write_video(tmp / f"compare_step{tag}_3s.mp4", panels)
        stills = panels[[0, 3, 7, 15, 23, 31, 39, 47]]
        grid = np.concatenate((np.concatenate(stills[:4], axis=1), np.concatenate(stills[4:], axis=1)))
        if not cv2.imwrite(str(tmp / f"step{tag}_3s_grid.png"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR)):
            raise RuntimeError("Could not write the dashboard frame grid")
        for file in tmp.iterdir():
            file.replace(samples / file.name)


def psnr(mse):
    return 10 * torch.log10(4 / mse.clamp_min(1e-12))


@torch.no_grad()
def evaluate(model, codec, windows, clip, out, step, guard):
    with guard.burst():
        video, actions = (t.cuda() for t in windows)
        hist, target = video[:, :4], video[:, 4]
        gen = torch.Generator(device="cuda")
        val_loss = loss(model, codec, hist, target, actions, gen.manual_seed(EVAL_SEED)).item()
        clean = codec.encode(target, hist[:, -1])
        context = model.context(hist)
        target_rgb = rgb_float(target)
        native_scores, pixel_scores = [], []
        sdpa, amp = model_compute()
        with sdpa, amp:
            for i, sigma in enumerate(PIXEL_SIGMAS):
                s = clean.new_full((len(clean),), sigma)
                gen.manual_seed(EVAL_SEED + i + 1)
                offset = torch.randn((len(clean), 3, 1, 1), device="cuda", generator=gen) * 0.3
                noise = torch.randn(target_rgb.shape, device="cuda", generator=gen)
                noisy_rgb = (target_rgb + offset) + sigma * noise
                noisy = codec.encode_difference(noisy_rgb - rgb_float(hist[:, -1]))
                # Account for the RGB white and channel-offset noise after the
                # orthogonal transform and component scaling. The network takes
                # a single sigma, so use their pooled RMS inside its trained range.
                offset_energy = codec.basis.reshape(12, 3, 4).sum(-1).square().sum(-1)
                matched_sigma = ((sigma ** 2 + 0.3 ** 2 * offset_energy) / codec.scale.square()).mean().sqrt()
                matched = model.denoise(context, noisy, actions, matched_sigma.clamp(0.01, 5).expand_as(s))
                matched = rgb_float(codec.decode(matched, hist[:, -1]))
                pixel_scores.append(psnr((matched - target_rgb).square().mean()))

                gen.manual_seed(EVAL_SEED + 100 + i)
                noisy = clean + sigma * torch.randn(clean.shape, device="cuda", generator=gen)
                native = model.denoise(context, noisy, actions, s)
                native = rgb_float(codec.decode(native, hist[:, -1]))
                native_scores.append(psnr((native - target_rgb).square().mean()))
        native_scores, pixel_scores = torch.stack(native_scores).tolist(), torch.stack(pixel_scores).tolist()
    frames, slots, _ = clip
    roll = rollout(model, codec, frames, slots, guard)
    gt = frames[:, 4:]
    write_media(out, step, gt, roll)
    errors = (rgb_float(roll) - rgb_float(gt)).square().mean((0, 2, 3, 4))
    return {
        "step": step, "val_loss": val_loss, "val_psnr": np.mean(pixel_scores).item(),
        **{f"val_h{i}": score for i, score in enumerate(pixel_scores, 1)},
        "native_psnr": np.mean(native_scores).item(),
        **{f"native_h{i}": score for i, score in enumerate(native_scores, 1)},
        "rollout_psnr": psnr(errors.mean()).item(),
        **{f"rollout_h{i}_psnr": psnr(errors[i - 1]).item() for i in (1, 2, 3, 4, 5, 16, 32, 48)},
    }


@torch.no_grad()
def rollout(model, codec, frames, actions, guard, resets=(), *, sampler=next_frame):
    frames, slots = frames.cuda(), actions.cuda()
    hist = frames[:, :4]
    rng = torch.Generator(device=frames.device)
    result = []
    for i in range(frames.size(1) - 4):
        with guard.burst():
            if i in resets:
                hist = frames[:, i:i + 4]
            pred = sampler(model, codec, hist, slots[:, i:i + 5], rng.manual_seed(ROLLOUT_SEED + i))
            hist = torch.cat((hist[:, 1:], pred[:, None]), dim=1)
            result.append(pred)
    return torch.stack(result, dim=1).cpu()
