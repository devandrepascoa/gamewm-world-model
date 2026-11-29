from types import SimpleNamespace
import hashlib

import numpy as np
import pytest
import torch

from gamewm.models import loader96, vae96_world as world
from gamewm.models.vae96 import KIND as CODEC_KIND
from gamewm.scripts import edm_play, vae96_play


def test_sampler_evaluation_counts_and_endpoints():
    x = torch.randn(2, 8, 3, 4)
    expected = torch.ones_like(x)
    for count in world.EVALUATION_COUNTS:
        seen = []

        def model(sample, sigma):
            seen.append(sigma)
            return expected

        actual = world.integrate_frame(model, x, count)
        assert len(seen) == count and seen[0] == 5 and all(s > 0 for s in seen)
        torch.testing.assert_close(actual, expected)
    with pytest.raises(ValueError, match="evaluations"):
        world.integrate_frame(model, x, 4)


def test_loader_checks_checkpoint_codec_and_manifest(tmp_path, monkeypatch):
    path, export = (tmp_path / name for name in ("world.pt", "codec.pt"))
    frozen = {"scale": torch.tensor([1.0, 2.0])}
    state = {"kind": world.KIND, "step": 88, "codec": frozen, "codec_step": 12,
             "manifest_sha256": "native"}
    torch.save(state, path)
    codec_export = {"kind": CODEC_KIND, "step": 12, "manifest_sha256": "native", "codec": frozen}
    torch.save(codec_export, export)
    monkeypatch.setattr(world, "restore_world", lambda checkpoint, _: ("model", "codec", checkpoint["step"]))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".pt.sha256").write_text(digest + "  world.pt\n")
    net = loader96.load_vae_net(path, "cpu", manifest="native", codec_path=export)
    assert net.step == 88 and net.checkpoint_sha256 == digest and net.checkpoint_hash_verified
    assert net.codec_sha256 == loader96.codec_sha256(frozen)
    with pytest.raises(ValueError, match="checkpoint SHA-256"):
        loader96.load_vae_net(path, "cpu", codec_path=export, expected_checkpoint_sha="0" * 64)
    with pytest.raises(ValueError, match="manifest hash"):
        loader96.load_vae_net(path, "cpu", manifest="wrong", codec_path=export)
    checkpoint_with_claim = tmp_path / "claim.pt"
    torch.save({**state, "codec_sha256": net.codec_sha256}, checkpoint_with_claim)
    with pytest.raises(FileNotFoundError, match="codec.pt"):
        loader96.load_vae_net(checkpoint_with_claim, "cpu", manifest="native")
    assert loader96.load_vae_net(checkpoint_with_claim, "cpu", manifest="native",
                                     expected_codec_sha=net.codec_sha256).step == 88
    torch.save({**codec_export, "codec": {"scale": torch.tensor([1.0, 2.1])}}, export)
    with pytest.raises(ValueError, match="embedded codec hash"):
        loader96.load_vae_net(path, "cpu", manifest="native", codec_path=export)


def test_rgb8_adapter_matches_the_shared_sampler(monkeypatch):
    calls = []

    def sampler(model, codec, obs, slots, generator, *, check_finite, evaluations):
        calls.append((model, codec, obs, slots, generator.initial_seed(), check_finite, evaluations))
        return obs[:, -1]

    monkeypatch.setattr(world, "next_frame", sampler)
    net = loader96.VAENet.__new__(loader96.VAENet)
    net.model, net.codec = "model", "codec"
    history = np.arange(4 * 64 * 96 * 3, dtype=np.int64).astype(np.uint8).reshape(4, 64, 96, 3)
    slots = np.array([2, 4, 1, 7, 8], dtype=np.int64)
    frame, _ = vae96_play.sample_frame(net, vae96_play.DEFAULT_STEPS, history, slots,
                                      vae96_play.evaluator_seed(0, 0), torch.device("cpu"))
    assert np.array_equal(frame, history[-1])
    _, _, obs, ids, seed, finite, count = calls[0]
    assert obs.dtype == torch.uint8 and obs.shape == (1, 4, 3, 64, 96)
    assert ids.dtype == torch.int64 and np.array_equal(ids[0].numpy(), slots)
    assert seed == vae96_play.ROLLOUT_SEED and finite and count == 1


def test_slot_miss_share_counts_each_slot_once():
    stats = edm_play.LatencyStats()
    stats.add(90, None, 1, miss=True)
    stats.skip(1)
    stats.add(21, None, 2)
    assert stats.miss_pct() == pytest.approx(200 / 3)
    assert stats.summary()["skipped"] == 1


def test_sdl_latches_reset_and_overlay(monkeypatch):
    pygame = pytest.importorskip("pygame")
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(edm_play, "warmup", lambda *_, **__: None)
    seed = np.zeros((4, 64, 96, 3), dtype=np.uint8)
    slots = np.array([2, 3, 4, 5, 6], dtype=np.int64)
    observed = []
    rendered = []
    original_overlay = edm_play.overlay_lines

    def overlay(*args, **kwargs):
        lines = original_overlay(*args, **kwargs)
        rendered.extend(lines)
        return lines

    monkeypatch.setattr(edm_play, "overlay_lines", overlay)

    def draw(_model, count, history, ids, noise_seed, _device):
        observed.append((history.copy(), ids.copy(), noise_seed))
        events = (pygame.K_RIGHT, pygame.K_r, pygame.K_LEFT, pygame.K_q)
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=events[len(observed) - 1]))
        return np.full_like(history[0], len(observed)), 1.25

    result = edm_play.run_interactive(
        SimpleNamespace(), 1, seed, slots, steps=1, checkpoint_step=88, checkpoint_name="world",
        neutralize_seed_actions=False, scale=6, device=torch.device("cpu"), sample=draw,
        seed_for_tick=vae96_play.evaluator_seed, title="VAE96",
    )
    assert [int(ids[-1]) for _, ids, _ in observed] == [0, 8, 0, 4]
    assert np.array_equal(observed[0][0], observed[2][0])
    assert np.array_equal(observed[0][1], observed[2][1])
    assert observed[0][2] == observed[2][2] == vae96_play.ROLLOUT_SEED
    assert observed[1][0][-1, 0, 0, 0] == 1 and observed[1][1][:4].tolist() == [3, 4, 5, 0]
    assert result["presented"] == 2 and result["snapshot_p95_ms"] is not None
    for field in ("act", "bits", "tick", "FPS", "ckpt world @ 88", "p50", "p95", "event->present", "miss"):
        assert field in " ".join(rendered)


@pytest.mark.parametrize("fps", (8, 16))
def test_headless_cap_after_an_overrun(monkeypatch, fps):
    clock = [0.]
    duration = 1 / fps
    presented = []

    def sleep(seconds):
        clock[0] += seconds

    class Writer:
        frames = 0

        def __init__(self, *_):
            pass

        def write(self, _):
            presented.append(clock[0])
            self.frames += 1

        def close(self):
            pass

    def sample(*_):
        clock[0] += 1.92 * duration if not presented else .016 * duration
        return np.zeros((64, 96, 3), dtype=np.uint8), 1

    monkeypatch.setattr(edm_play.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(edm_play.time, "sleep", sleep)
    monkeypatch.setattr(edm_play, "Mp4Writer", Writer)
    monkeypatch.setattr(edm_play, "warmup", lambda *_, **__: None)
    monkeypatch.setattr(edm_play, "render_headless_image", lambda *_: None)
    result = edm_play.run_headless(
        None, None, np.zeros((4, 64, 96, 3), dtype=np.uint8), np.zeros(5, dtype=np.int64),
        "unused", max_ticks=4, fps=fps, device=torch.device("cpu"), sample=sample,
    )
    assert len(presented) >= 2
    assert min(np.diff(presented)) == pytest.approx(duration)
    assert result["fps"] <= fps + 1e-9
    assert result["presented"] + result["skipped"] == 4
    assert result["misses"] == 1
