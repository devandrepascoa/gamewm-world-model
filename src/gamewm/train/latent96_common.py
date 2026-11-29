"""Shared run bookkeeping, GPU admission, and native dashboard media."""
import csv
import ctypes
import fcntl
import json
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from gamewm.models.latent96_tokenizer import from_uint8, to_uint8

ROLLOUT_FRAMES = 48
STRATA = (0.20, 0.15, 0.30, 0.35)


class BudgetExpired(Exception):
    pass


class ThermalGuard:
    """One-GPU NVML admission with hysteresis and an 85% maximum training duty cycle."""

    def __init__(self, deadline=None):
        self.deadline = deadline
        self.temperature = None
        self.max_temperature = 0
        self.wait_seconds = 0.0
        self.last_submit = None
        self.nvml = ctypes.CDLL("libnvidia-ml.so.1")
        self.check(self.nvml.nvmlInit_v2())
        count = ctypes.c_uint()
        self.check(self.nvml.nvmlDeviceGetCount_v2(ctypes.byref(count)))
        if count.value != 1 or torch.cuda.device_count() != 1:
            raise RuntimeError("thermal sensor binding requires exactly one physical and visible NVIDIA GPU")
        self.handle = ctypes.c_void_p()
        self.check(self.nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(self.handle)))

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError(f"NVML failed with code {code}; GPU work stopped")

    def read(self):
        value = ctypes.c_uint()
        self.check(self.nvml.nvmlDeviceGetTemperature(self.handle, 0, ctypes.byref(value)))
        self.temperature = value.value
        self.max_temperature = max(self.temperature, self.max_temperature)
        if self.temperature >= 80:
            raise RuntimeError(f"GPU reached {self.temperature} C; stopping this process")
        return self.temperature

    def budget(self):
        if self.deadline is not None and time.time() >= self.deadline:
            raise BudgetExpired

    def wait(self, seconds):
        self.budget()
        if self.deadline is not None:
            seconds = min(seconds, max(0, self.deadline - time.time()))
        time.sleep(seconds)
        self.wait_seconds += seconds

    def __call__(self):
        torch.cuda.synchronize()
        finished = time.monotonic()
        self.budget()
        temperature = self.read()
        if self.last_submit is not None:
            # Counting CPU time in the burst overestimates GPU duty, which errs toward cooling.
            self.wait((finished - self.last_submit) * (1 / 0.85 - 1))
        if temperature >= 75 or self.read() >= 75:
            while self.read() > 70:
                self.wait(1.0)
        self.budget()
        self.last_submit = time.monotonic()


def setup_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; PyTorch cannot access an NVIDIA GPU")
    torch.set_float32_matmul_precision("high")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("this pipeline requires native CUDA bfloat16")
    print(f"CUDA {torch.cuda.get_device_name()}", flush=True)


def amp():
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16)


def atomic_text(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(value)
    temp.replace(path)


def save_checkpoint(path, state):
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temp)
    temp.replace(path)


def lock_run(out, resume):
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if resume:
        if not (out / "latest.pt").is_file():
            raise FileNotFoundError(out / "latest.pt")
    elif any(p.name != ".lock" for p in out.iterdir()):
        raise FileExistsError(f"{out} is occupied; use --resume or choose a fresh run directory")
    return lock


def configure(out, config, resume):
    path = out / "config.yaml"
    if resume:
        if yaml.safe_load(path.read_text()) != config:
            raise ValueError("resume configuration differs from the original run")
    else:
        atomic_text(path, yaml.safe_dump(config))


def csv_row(path, row):
    exists = path.is_file()
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=row)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def recover_csv(out, step):
    for name in ("log.csv", "metrics.csv"):
        path = out / name
        if not path.is_file():
            continue
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            columns = reader.fieldnames
            rows = [row for row in reader if int(row["step"]) <= step]
        temp = path.with_suffix(".csv.tmp")
        with temp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(path)


def rng_state(rng):
    return {
        "numpy_rng": rng.bit_generator.state,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(),
    }


def restore_rng(rng, state):
    rng.bit_generator.state = state["numpy_rng"]
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])


def runtime(out, step, steps, loss, seconds, guard):
    atomic_text(out / "runtime.json", json.dumps({
        "step": step, "ts": time.time(), "total_steps": steps, "loss": loss,
        "s_per_step": seconds, "temp": guard.temperature, "max_temp": guard.max_temperature,
        "thermal_wait_s": guard.wait_seconds, "mem_used_mb": int(torch.cuda.memory_allocated() / 2**20),
        "mem_reserved_mb": int(torch.cuda.max_memory_reserved() / 2**20),
    }))


def mirror_windows(clip, picked):
    """Mirror native CHW frames left/right and preserve the two button bits."""
    clip.frames[picked] = clip.frames[picked, ..., ::-1]
    slots = clip.act[picked]
    clip.act[picked] = np.take((0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7), slots)
    return clip


def training_clip(data, batch, rng, strata_weights=None):
    clip = data.sample_clip(batch, rng, length=5, strata_weights=strata_weights)
    return mirror_windows(clip, rng.random(batch) < 0.5)


def long_clip(dataset, seed):
    """Find a fixed 4+48 clip with every frame and incoming action passing Native96 masks."""
    rng = np.random.default_rng(seed)
    length = 4 + ROLLOUT_FRAMES
    offsets = (*range(0, length - 4, 4), length - 5)
    for _ in range(4096):
        clip = dataset.sample_clip(1, rng, length=5)
        run, start = int(clip.run_ids[0]), int(clip.starts[0])
        if not all(dataset.is_eligible(run, start + offset, 5) for offset in offsets):
            continue
        frames = np.array(dataset.shard(run)[start:start + length])
        slots = dataset.actions(run)[start - 1:start + length - 1].copy()
        if not np.array_equal(slots[:5], clip.act[0]):
            raise RuntimeError("Native96 incoming action alignment mismatch")
        return torch.from_numpy(frames).permute(0, 3, 1, 2)[None], torch.from_numpy(slots)[None]
    raise RuntimeError(f"no eligible {length}-frame clip found in {dataset.split}/{dataset.which}")


def psnr(mse):
    return 10 * torch.log10(4 / mse.clamp_min(1e-12))


def rgb_array(pixels):
    return pixels[0].detach().cpu().permute(0, 2, 3, 1).contiguous().numpy()


def check_media():
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg with the libx264 encoder is required")
    encoders = subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], text=True)
    if "libx264 " not in encoders:
        raise RuntimeError("ffmpeg lacks the libx264 encoder")


def video(path, frames):
    _, height, width, _ = frames.shape
    temp = path.with_suffix(".tmp.mp4")
    subprocess.run([
        "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{width}x{height}", "-framerate", "16", "-i", "pipe:0",
        "-an", "-c:v", "libx264", "-threads", "2", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(temp),
    ], input=np.ascontiguousarray(frames).tobytes(), check=True)
    temp.replace(path)


def write_media(out, step, ctx, gt, pred, *, training=False):
    folder = out / "samples"
    folder.mkdir(exist_ok=True)
    gt, pred = rgb_array(gt), rgb_array(pred)
    if len(gt) != ROLLOUT_FRAMES or gt.shape != pred.shape:
        raise ValueError("dashboard media requires 48 aligned RGB frames")
    tag = f"{step:07d}_ctx{ctx}"
    paired = np.concatenate((gt, pred), axis=2)
    titles = np.zeros((len(gt), 16, paired.shape[2], 3), dtype=np.uint8)
    for title in titles:
        cv2.putText(title, "GT", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,) * 3, 1)
        cv2.putText(title, "MODEL", (gt.shape[2] + 3, 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,) * 3, 1)
    paired = np.concatenate((titles, paired), axis=1)
    video(folder / f"long_{tag}_3s.mp4", pred)
    if training:
        video(folder / f"train_gt_{tag}_3s.mp4", gt)
    chosen = paired[[0, 3, 7, 15, 23, 31, 39, 47]]
    montage = np.concatenate((np.concatenate(chosen[:4], axis=1),
                              np.concatenate(chosen[4:], axis=1)), axis=0)
    ok, image = cv2.imencode(".png", cv2.cvtColor(montage, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("PNG encoder failed")
    grid = folder / f"step{tag}_3s_grid.png"
    temp = grid.with_suffix(".png.tmp")
    temp.write_bytes(image.tobytes())
    temp.replace(grid)
    video(folder / f"compare_step{tag}_3s.mp4", paired)


@torch.inference_mode()
def reconstruct_clip(tokenizer, clip, guard):
    parts = []
    for frames in clip.split(8, dim=1):
        guard()
        with amp():
            frames = from_uint8(frames.cuda())
            parts.append(to_uint8(tokenizer(frames.flatten(0, 1))).unflatten(0, frames.shape[:2]))
    return torch.cat(parts, dim=1)
