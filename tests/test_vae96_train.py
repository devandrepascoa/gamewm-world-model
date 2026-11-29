"""Run the v9 trainer CLI on synthetic CPU data with its real evaluation and output paths."""
import csv
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from gamewm.models import vae96_world as world
from gamewm.data.residual96 import Staging
from gamewm.train import vae96_eval as evaluation, vae96_train as trainer
from gamewm.train.residual96_eval import check_media
from gamewm.train.residual96_runtime import ThermalGuard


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

    def decode(self, latent, *, check_finite=False):
        return world.rgb8(F.interpolate(latent[:, :3], scale_factor=4))


class CPUAdmission:
    temperature = max_temperature = 0
    duty_wait = cooldown_wait = 0.0
    burst_seconds = 0.0

    def __init__(self, deadline, **_):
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


class SyntheticStaging(Staging):
    def __init__(self, *_):
        self.frames = torch.empty(32, 7, 3, 64, 96, dtype=torch.uint8)
        self.slots = torch.empty(32, 7, dtype=torch.int64)

    def fill(self, offset, count, length, rng):
        pixels = torch.from_numpy(rng.integers(0, 256, (count, length), dtype=np.uint8))
        frames = self.frames[offset:offset + count, :length]
        slots = self.slots[offset:offset + count, :length]
        frames.copy_(pixels[:, :, None, None, None])
        slots.copy_((torch.arange(length) + offset).remainder(12))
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

    def cpu_next(model, codec, history, actions, generator, *, check_finite=False):
        return world.sample_latents(model, codec, world.encode_frames(codec, history), actions, generator,
                                    check_finite=check_finite)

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
    replace = Path.replace

    def verify_timing_before_checkpoint(path, target):
        if path == out / "latest.pt.tmp":
            pending = torch.load(path, weights_only=True)
            step = pending["step"]
            if step:
                with (out / "log.csv").open(newline="") as stream:
                    rows = {int(row["step"]): row for row in csv.DictReader(stream)}
                assert rows[step]["timing_updates"] == "2"
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", verify_timing_before_checkpoint)

    def run_cli():
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(2)
            trainer.main()
        finally:
            torch.set_num_threads(threads)

    run_cli()

    with (out / "log.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        assert tuple(reader.fieldnames) == trainer.STEP_COLUMNS + trainer.TIMING_COLUMNS
        log = list(reader)
        assert [int(row["step"]) for row in log] == [1, 2]
        assert log[0]["staging_s_per_update"] == "" and int(log[1]["timing_updates"]) == 2
        assert all(float(log[1][field]) >= 0 for field in trainer.TIMING_COLUMNS)
    with (out / "metrics.csv").open(newline="") as stream:
        scores = list(csv.DictReader(stream))
    assert [int(row["step"]) for row in scores] == [0, 2]
    assert all(np.isfinite(float(value)) for row in scores for value in row.values())
    assert {"val_h1", "val_h4", "native_h1", "native_h4", "rollout_h48_psnr"} <= scores[-1].keys()
    assert {"val_codec_ceiling_psnr", "val_dynamics_psnr", "val_headroom_db",
            "rollout_codec_ceiling_h48_psnr", "rollout_dynamics_h48_psnr", "rollout_headroom_h48_db",
            "rollout_dynamics_gate_pass", "val_dynamics_gate_pass"} <= scores[-1].keys()
    checkpoint = torch.load(out / "latest.pt", weights_only=True)
    assert checkpoint["kind"] == world.KIND and checkpoint["step"] == 2
    assert checkpoint["optimizer"]["state"][0]["step"].item() == 2
    assert {"config.yaml", "runtime.json", "profile.json"} <= {path.name for path in out.iterdir()}
    assert "2026-11-29_11_codec-relative-evaluation" in (out / "config.yaml").read_text()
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

    with monkeypatch.context() as final_report:
        final_report.setattr(trainer, "profile", unexpected_update)
        final_report.setattr(trainer.Trainer, "update", unexpected_update)
        run_cli()
    assert trainer.reported_steps(out) == {0, 2}
    assert all((out / "samples" / name).stat().st_size for name in names)
    resumed = torch.load(out / "latest.pt", weights_only=True)
    assert resumed["step"] == 2 and resumed["optimizer"]["state"][0]["step"].item() == 2
    print("Verified final-report resume: restored missing metrics and media with zero optimizer updates.")

    # Legacy checkpoint and log schema, with an update beyond the saved checkpoint.
    resumed.pop("thermal")
    resumed["steps"] = 4
    torch.save(resumed, out / "latest.pt")
    raw_columns = list(scores[0])[:list(scores[0]).index("val_codec_ceiling_psnr")]
    with (out / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=raw_columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(scores)
    with (out / "log.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=trainer.STEP_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(log)
        writer.writerow({**log[-1], "step": 3, "loss": -1})
    monkeypatch.setattr(sys, "argv", ["vae96_train", "--resume", "--skip-preflight", "--force", "--out", str(out)])
    monkeypatch.setattr(trainer, "profile", unexpected_update)
    run_cli()
    with (out / "log.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        assert tuple(reader.fieldnames) == trainer.STEP_COLUMNS + trainer.TIMING_COLUMNS
        merged = list(reader)
    assert [int(row["step"]) for row in merged] == [1, 2, 3, 4]
    assert [tuple(row[k] for k in trainer.STEP_COLUMNS) for row in merged[:2]] == [
        tuple(row[k] for k in trainer.STEP_COLUMNS) for row in log
    ]
    assert float(merged[2]["loss"]) >= 0 and merged[3]["timing_updates"] == "2"
    assert trainer.reported_steps(out) == {0, 2, 4}
    with (out / "metrics.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames[:len(raw_columns)] == raw_columns
        old, _, new = list(reader)
    assert {k: old[k] for k in raw_columns} == {k: scores[0][k] for k in raw_columns}
    assert old["rollout_dynamics_psnr"] == "" and np.isfinite(float(new["rollout_dynamics_psnr"]))
    checkpoint = torch.load(out / "latest.pt", weights_only=True)
    assert checkpoint["step"] == 4 and checkpoint["optimizer"]["state"][0]["step"].item() == 4


@pytest.mark.parametrize("interpreter_args", [
    ("-m",),
    ("-u", "-m"),
    ("--check-hash-based-pycs", "never", "-W", "ignore", "-Xdev", "-um"),
])
def test_detached_occupied_run_preserves_logs(tmp_path, interpreter_args):
    out = tmp_path / "occupied"
    out.mkdir()
    log = out / "log.csv"
    process = out / "process.log"
    log.write_bytes(b"step,loss\n1,0.7\n")
    process.write_bytes(b"original process failure\n")
    repo = Path(__file__).resolve().parents[1]
    result = subprocess.run([
        str(repo / "scripts/detach.sh"), str(process), sys.executable, *interpreter_args, "gamewm.train.vae96_train",
        "--out", str(out), "--codec", str(tmp_path / "codec.pt"),
    ], cwd=repo, env={**os.environ, "PYTHONPATH": str(repo / "src")},
       capture_output=True, text=True, timeout=30, check=True)
    assert not result.stdout and "is occupied" in result.stderr
    assert log.read_bytes() == b"step,loss\n1,0.7\n"
    assert process.read_bytes() == b"original process failure\n"
    assert not process.with_name("process.log.1").exists()
    assert not (out / ".lock").exists()


@pytest.mark.parametrize("resume", [False, True])
def test_admitted_detached_run_closes_caller_pipes(tmp_path, resume):
    repo = Path(__file__).resolve().parents[1]
    out, release = (tmp_path / name for name in ("run", "release"))
    log, rotated = out / "process.log", out / "process.log.1"
    child = tmp_path / "cpu-child"
    child.write_text(f"""#!{sys.executable}
import sys
from pathlib import Path
import time
from gamewm.train import vae96_train
sys.argv = sys.argv[sys.argv.index("gamewm.train.vae96_train"):]
vae96_train.require_cuda = lambda: None
vae96_train.check_media = lambda: None
def wait_for_test(args):
    until = time.monotonic() + 20
    while not Path({str(release)!r}).exists() and time.monotonic() < until:
        time.sleep(0.02)
    (args.out / "done").touch()
vae96_train.train = wait_for_test
vae96_train.main()
""")
    child.chmod(0o755)
    if resume:
        out.mkdir()
        (out / "latest.pt").touch()
        with log.open("w") as stream:
            stream.write("older process output\n")
            stream.truncate(trainer.PROCESS_LOG_ROTATE_BYTES)
        previous_inode = log.stat().st_ino
    try:
        result = subprocess.run([
            str(repo / "scripts/detach.sh"), str(log), str(child), "-u", "-m", "gamewm.train.vae96_train",
            "--out", str(out), *(["--resume"] if resume else ["--codec", str(tmp_path / "codec.pt")]),
        ], cwd=repo, env={**os.environ, "PYTHONPATH": str(repo / "src")},
           capture_output=True, text=True, timeout=10, check=True)
        assert result.stdout.startswith("detached pid ") and not result.stderr
        assert not (out / "done").exists()
        assert log.read_text().startswith("detached pid ")
        if resume:
            assert rotated.stat().st_ino == previous_inode
            with rotated.open() as stream:
                assert stream.readline() == "older process output\n"
        else:
            assert not rotated.exists()
    finally:
        release.touch()


@pytest.mark.parametrize("alias", ["direct", "symlink", "hardlink", "backup"])
def test_process_log_cannot_rotate_a_checkpoint(tmp_path, alias):
    out = tmp_path / "run"
    out.mkdir()
    checkpoint = out / "latest.pt"
    with checkpoint.open("wb") as stream:
        stream.write(b"checkpoint data")
        stream.truncate(trainer.PROCESS_LOG_ROTATE_BYTES)
    destination = tmp_path / "process.log"
    if alias == "direct":
        destination = checkpoint
    elif alias == "symlink":
        destination.symlink_to(checkpoint)
    elif alias == "hardlink":
        destination.hardlink_to(checkpoint)
    else:
        with destination.open("wb") as stream:
            stream.truncate(trainer.PROCESS_LOG_ROTATE_BYTES)
        destination.with_name("process.log.1").hardlink_to(checkpoint)
    with pytest.raises(ValueError, match="overwrite a run artifact"):
        trainer.configure_process_log(destination, out)
    with checkpoint.open("rb") as stream:
        assert stream.read(15) == b"checkpoint data"
    backup = destination.with_name(destination.name + ".1")
    assert backup.samefile(checkpoint) if alias == "backup" else not backup.exists()


def test_prefetch_does_not_commit_unconsumed_rng():
    counts = [(26, 6, 0, 0), (19, 7, 4, 2), (20, 6, 5, 1)]
    serial, parallel = np.random.default_rng(90), np.random.default_rng(90)
    with ThreadPoolExecutor(max_workers=1) as worker:
        prefetch = trainer.WindowPrefetch(SyntheticStaging(), SyntheticStaging(), worker)
        prefetch.submit(counts[0], parallel)
        pointers = []
        for i, row in enumerate(counts):
            next_counts = counts[i + 1] if i + 1 < len(counts) else None
            expected = SyntheticStaging().prepare(row, serial)
            observed = prefetch.take(parallel, next_counts)
            pointers.append(observed[0][0].data_ptr())
            assert parallel.bit_generator.state == serial.bit_generator.state
            for pair, reference in zip(observed, expected, strict=True):
                for tensor, truth in zip(pair, reference, strict=True):
                    torch.testing.assert_close(tensor, truth)
        assert pointers[0] == pointers[2] and pointers[0] != pointers[1]


def test_tunable_guard_policy(monkeypatch):
    with pytest.raises(ValueError, match="pause < 80"):
        ThermalGuard(None, pause_temp=80)

    guard = ThermalGuard.__new__(ThermalGuard)
    guard.duty, guard.pause_temp, guard.resume_temp = 0.8, 76, 73
    guard.duty_wait = guard.cooldown_wait = guard.burst_seconds = guard.eligible_at = 0.0
    guard.temperature, guard.deadline, guard.error = 76, None, None
    clock = [0.0]

    def wait(seconds):
        clock[0] += seconds
        if seconds == 0.25:
            guard.temperature -= 1

    monkeypatch.setattr(guard, "wait", wait)
    monkeypatch.setattr(guard, "sample", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr("gamewm.train.residual96_runtime.time.monotonic", lambda: clock[0])
    with guard.burst():
        clock[0] += 0.4
    assert guard.temperature == 73 and guard.cooldown_wait == pytest.approx(0.75)
    assert guard.burst_seconds == pytest.approx(0.4) and guard.eligible_at == pytest.approx(1.25)
    guard.before()
    assert guard.duty_wait == pytest.approx(0.1)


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
