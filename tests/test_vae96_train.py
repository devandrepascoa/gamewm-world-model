"""Run the v9 trainer CLI on synthetic CPU data with its real evaluation and output paths."""
import csv
from contextlib import nullcontext
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from gamewm.models import vae96_world as world
from gamewm.train import vae96_eval as evaluation, vae96_train as trainer
from gamewm.train.residual96_eval import check_media


class TinyDenoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(0.01))

    def denoise(self, context, noisy, slots, sigma):
        return 0.45 * noisy + self.bias * context[:, -8:] + 0.0001 * slots[:, -1, None, None, None]


class TinyCodec(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("pixel_noise_sigmas", torch.tensor([0.05, 0.2, 0.5, 1.0]))

    def encode_pixels(self, rgb):
        return F.avg_pool2d(rgb, 4).repeat(1, 3, 1, 1)[:, :8]

    def encode(self, rgb):
        return self.encode_pixels(world.rgb_float(rgb))

    def decode(self, latent):
        return world.rgb8(F.interpolate(latent[:, :3], scale_factor=4))


class CPUAdmission:
    temperature = max_temperature = 0
    duty_wait = cooldown_wait = 0.0

    def __init__(self, deadline):
        self.deadline = deadline

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    burst = staticmethod(nullcontext)

    def memory(self):
        return dict(peak_allocated_mib=0, peak_reserved_mib=0, peak_device_sampled_mib=0)

    def check(self):
        pass


class SyntheticStaging:
    def __init__(self, *_):
        pass

    def clip(self, offset, count, length, rng):
        pixels = torch.from_numpy(rng.integers(0, 256, (count, length), dtype=np.uint8))
        frames = pixels[:, :, None, None, None].expand(-1, -1, 3, 64, 96).clone()
        slots = (torch.arange(length) + offset).remainder(12).expand(count, -1)
        return frames, slots


def test_two_update_cpu_cli(tmp_path, monkeypatch):
    try:
        check_media()
    except RuntimeError as exc:
        pytest.skip(str(exc))

    manifest = {"levels": []}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    out = tmp_path / "run"
    clip = torch.randint(256, (1, 52, 3, 64, 96), dtype=torch.uint8,
                         generator=torch.Generator().manual_seed(41))
    slots = torch.arange(52)[None].remainder(12)
    codec_path = tmp_path / "codec.pt"
    torch.save(TinyCodec().state_dict(), codec_path)

    class Dataset:
        root = data = tmp_path

        def __init__(self, *_, **__):
            pass

    def load_test_codec(path, _manifest):
        codec = TinyCodec()
        codec.load_state_dict(torch.load(path, weights_only=True))
        return codec, {
            "self_test": {"synthetic": True, "reconstruction_psnr": 36.0, "frame_psnr": [36.0] * 5},
            "step": 1, "smoke": False,
        }

    def cpu_next(model, codec, history, actions, generator):
        return world.sample_latents(model, codec, world.encode_frames(codec, history), actions, generator)

    def cpu_compute():
        return nullcontext(), nullcontext()

    amp = torch.autocast

    def cpu_autocast(device_type, *args, **kwargs):
        if device_type == "cuda":
            return nullcontext()
        return amp(device_type, *args, **kwargs)

    hooks = {
        "Native96": Dataset,
        "build_pools": lambda _: ({}, {"synthetic": True}),
        "fixed_windows": lambda _: (clip[:, :5], slots[:, :5]),
        "frozen_rollout": lambda _: (clip, slots, {"run": "synthetic", "start": 1}),
        "load_codec": load_test_codec,
        "ThermalGuard": CPUAdmission,
        "Staging": SyntheticStaging,
        "VAE96": TinyCodec,
        "VAEWorld96": TinyDenoiser,
        "SMOKE_STEPS": 2,
        "require_cuda": lambda: None,
        "latency": lambda *_: {"batch1_p95_ms": 0.0},
    }
    for name, value in hooks.items():
        monkeypatch.setattr(trainer, name, value)
    monkeypatch.setattr(evaluation, "next_frame", cpu_next)
    monkeypatch.setattr(evaluation, "model_compute", cpu_compute)
    monkeypatch.setattr(world, "model_compute", cpu_compute)
    monkeypatch.setattr(torch, "autocast", cpu_autocast)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, **_: self)
    monkeypatch.setattr(nn.Module, "cuda", lambda self: self)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_rng_state", torch.random.get_rng_state)
    monkeypatch.setattr(torch.cuda, "set_rng_state", torch.random.set_rng_state)
    monkeypatch.setattr(torch, "manual_seed", torch.random.default_generator.manual_seed)
    monkeypatch.setattr(sys, "argv", [
        "vae96_train", "--smoke", "--profile-seconds", "0", "--codec", str(codec_path), "--out", str(out),
    ])

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        trainer.main()
    finally:
        torch.set_num_threads(threads)

    with (out / "log.csv").open(newline="") as stream:
        assert [int(row["step"]) for row in csv.DictReader(stream)] == [1, 2]
    with (out / "metrics.csv").open(newline="") as stream:
        scores = list(csv.DictReader(stream))
    assert [int(row["step"]) for row in scores] == [0, 2]
    assert all(np.isfinite(float(value)) for row in scores for value in row.values())
    assert {"val_h1", "val_h4", "native_h1", "native_h4", "rollout_h48_psnr"} <= scores[-1].keys()
    checkpoint = torch.load(out / "latest.pt", weights_only=True)
    assert checkpoint["kind"] == world.KIND and checkpoint["step"] == 2
    assert checkpoint["optimizer"]["state"][0]["step"].item() == 2
    assert {"config.yaml", "runtime.json", "profile.json"} <= {path.name for path in out.iterdir()}
    assert "2026-11-29_10_vae-codec-admission" in (out / "config.yaml").read_text()
    names = {
        "compare_step0000002_ctx0_3s.mp4", "long_0000002_ctx0_3s.mp4", "step0000002_ctx0_3s_grid.png",
    }
    assert all((out / "samples" / name).stat().st_size for name in names)
    print("Verified CPU CLI: 2 optimizer updates, metrics at 0 and 2, 48 RGB8 frames, 3 media files, v9 latest.pt.")

    # Emulate a campaign checkpoint taken after its last update, before final reporting.
    checkpoint["smoke"] = False
    torch.save(checkpoint, out / "latest.pt")
    with (out / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=scores[0])
        writer.writeheader()
        writer.writerow(scores[0])
    for name in names:
        (out / "samples" / name).unlink()
    monkeypatch.setattr(sys, "argv", ["vae96_train", "--resume", "--out", str(out)])

    def unexpected_update(*_, **__):
        pytest.fail("final-report resume must neither profile nor train")

    monkeypatch.setattr(trainer, "profile", unexpected_update)
    monkeypatch.setattr(trainer.Trainer, "update", unexpected_update)
    try:
        torch.set_num_threads(2)
        trainer.main()
    finally:
        torch.set_num_threads(threads)
    assert trainer.reported_steps(out) == {0, 2}
    assert all((out / "samples" / name).stat().st_size for name in names)
    resumed = torch.load(out / "latest.pt", weights_only=True)
    assert resumed["step"] == 2 and resumed["optimizer"]["state"][0]["step"].item() == 2
    print("Verified final-report resume: restored missing metrics and media with zero optimizer updates.")


@pytest.mark.parametrize(("pooled", "fifth", "smoke", "admit"), [
    (32.10, 32.07, False, True),
    (29.99, 32.07, False, False),
    (32.10, 29.99, False, False),
    (float("nan"), 32.07, False, False),
    (32.10, 32.07, True, False),
])
def test_production_codec_admission(tmp_path, monkeypatch, pooled, fifth, smoke, admit):
    class PoolPreflightReached(Exception):
        pass

    def stop_before_gpu(_):
        raise PoolPreflightReached

    args = SimpleNamespace(out=tmp_path, resume=False, smoke=False, steps=469840, hours=44,
                           gt_history_only=False, root=tmp_path, codec=tmp_path / "codec.pt")
    saved = {"self_test": {"reconstruction_psnr": pooled, "frame_psnr": [pooled] * 4 + [fifth]},
             "step": 128000, "smoke": smoke}
    (tmp_path / "manifest.json").write_text("{}")
    monkeypatch.setattr(trainer, "Native96", lambda *_, **__: SimpleNamespace(data=tmp_path, root=tmp_path))
    monkeypatch.setattr(trainer, "load_codec", lambda *_: (None, saved))
    monkeypatch.setattr(trainer, "build_pools", stop_before_gpu)
    if admit:
        with pytest.raises(PoolPreflightReached):
            trainer.train(args)
    else:
        with pytest.raises(ValueError, match=r"30\.0 dB pooled and frame five"):
            trainer.train(args)
