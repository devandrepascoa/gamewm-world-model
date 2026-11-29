from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from gamewm.data.residual96 import MIRROR_ACTION, Staging
from gamewm.models import vae96_world as world
from gamewm.train import vae96_train as trainer
from gamewm.train.vae96_train import restore_optimizer


def test_pixel_corruption_frequency_range_and_replay():
    generator = torch.Generator().manual_seed(867)
    frames = torch.full((20_000, 6, 3, 2, 2), 127, dtype=torch.uint8)
    state = generator.get_state()
    history, sigma = trainer.corrupt_history(frames, generator, enabled=True)
    generator.set_state(state)
    replay = trainer.corrupt_history(frames, generator, enabled=True)
    assert all(torch.equal(a, b) for a, b in zip((history, sigma), replay))
    clean = sigma[:, 0] == 0
    assert clean.float().mean().item() == pytest.approx(.625, abs=.012)
    assert torch.equal(sigma, sigma[:, :1].expand_as(sigma))
    positive = sigma[~clean, 0]
    assert positive.min() > 0 and positive.max() < .06
    for low in (0., .02, .04):
        assert ((positive >= low) & (positive < low + .02)).float().mean().item() == pytest.approx(1/3, abs=.02)
    assert torch.equal(history[clean], frames[clean, :4])
    # Pixel increments cannot be shared across frames/channels/pixels.
    varied = (history[~clean].flatten(1).amax(dim=1) != history[~clean].flatten(1).amin(dim=1))
    assert varied.float().mean().item() > .94
    assert (frames == 127).all()


def test_staging_flips_and_aligns_both_destination_slices():
    start = 3
    frames = np.arange(9 * 64 * 96 * 3, dtype=np.uint32).reshape(9, 64, 96, 3).astype(np.uint8)
    actions = np.array([1, 0, 4, 5, 6, 7, 11, 2, 3])
    staging = Staging.__new__(Staging)
    staging.dataset = SimpleNamespace(shard=lambda _: frames, actions=lambda _: actions)
    staging.pools = {6: SimpleNamespace(sample=lambda count, rng: [(0, start)] * count)}
    staging.frames = torch.empty(2, 6, 3, 64, 96, dtype=torch.uint8)
    staging.slots = torch.empty(2, 6, dtype=torch.int64)
    pixels, slots = staging.fill(0, 2, 6, SimpleNamespace(random=lambda _: np.array([.1, .9])))
    window = frames[start:start + 6]
    producing = actions[start - 1:start + 5]
    np.testing.assert_array_equal(pixels[0].permute(0, 2, 3, 1), window[:, :, ::-1])
    np.testing.assert_array_equal(pixels[1].permute(0, 2, 3, 1), window)
    np.testing.assert_array_equal(slots[0], MIRROR_ACTION[producing])
    np.testing.assert_array_equal(slots[1, :5], actions[start - 1:start + 4])
    np.testing.assert_array_equal(slots[1, 1:6], actions[start:start + 5])


def test_condition_and_adam_migration():
    old = nn.Linear(288, 8)
    opt = torch.optim.AdamW(old.parameters())
    x, sigma = torch.randn(2, 288), torch.tensor([[.0, .05, .2, .5], [.1, .0, .4, .01]])
    old(x).square().mean().backward()
    opt.step()
    new = nn.Linear(292, 8)
    state = world.pad_condition_weight({"condition.0.weight": old.weight})
    new.load_state_dict({"weight": state["condition.0.weight"], "bias": old.bias})
    migrated = torch.optim.AdamW(new.parameters())
    restore_optimizer(migrated, opt.state_dict(), new.weight)
    assert torch.equal(new.weight[:, :288], old.weight)
    assert torch.count_nonzero(new.weight[:, 288:]).item() == 0
    for name in ("exp_avg", "exp_avg_sq"):
        moment = migrated.state[new.weight][name]
        assert torch.equal(moment[:, :288], opt.state[old.weight][name])
        assert torch.count_nonzero(moment[:, 288:]).item() == 0
    assert migrated.state[new.weight]["step"] == opt.state[old.weight]["step"]
    prediction = new(torch.cat((x, torch.log1p(sigma / world.HISTORY_SIGMA_MAX)), dim=1))
    torch.testing.assert_close(prediction, old(x))
    assert torch.isfinite(prediction).all()
    prediction.square().mean().backward()
    migrated.step()
    assert torch.count_nonzero(new.weight[:, 288:]).item() > 0


def test_feedback_targets_actions_gradient_and_single_pass_limit(monkeypatch):
    class Codec:
        def encode(self, pixels):
            assert pixels.dtype == torch.uint8
            self.last_encode = pixels.clone()
            return world.rgb_float(pixels)

        def decode(self, latent):
            assert not torch.is_grad_enabled() and not latent.requires_grad
            return world.rgb8(latent)

    class Denoiser(nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = nn.Parameter(torch.tensor(.31))
            self.second_bias = nn.Parameter(torch.tensor(.23))
            self.calls = []

        def denoise(self, context, noisy, slots, sigma, history_sigma):
            param = self.second_bias if len(self.calls) else self.bias
            estimate = (param * context[:, -noisy.shape[1]:] + .27 * noisy)
            self.calls.append((context, noisy, slots, sigma, history_sigma, estimate.detach()))
            return estimate

    monkeypatch.setattr(world, "model_compute", lambda: (nullcontext(), nullcontext()))
    monkeypatch.setattr(torch, "autocast", lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, **_: self)
    monkeypatch.setattr(world, "sample_latents", lambda *_: pytest.fail("Training must not call the sampler"))
    frames = torch.arange(2 * 6 * 3 * 4, dtype=torch.uint8).reshape(2, 6, 3, 2, 2)
    slots = torch.arange(12).reshape(2, 6)
    codec = Codec()
    timings = trainer.StageTimings(True, False)
    encoded, aligned, _ = trainer.batch_inputs(
        (frames, slots), codec, torch.Generator().manual_seed(2), timings, feedback=True, corrupt=True)
    assert torch.equal(codec.last_encode.unflatten(0, frames.shape[:2])[:, 4:], frames[:, 4:])
    assert torch.equal(encoded[:, 4:], world.rgb_float(frames[:, 4:]))
    sigma = torch.tensor([[.02] * 4, [.055] * 4])

    def generator():
        return torch.Generator().manual_seed(197)

    model = Denoiser()
    value = trainer.backward_targets(model, codec, encoded, aligned, sigma, timings,
                                     feedback=True, generator=generator())
    assert torch.isfinite(value)
    ctx1, noisy1, ids1, s1, sh1, first_estimate = model.calls[0]
    ctx2, noisy2, ids2, s2, sh2, _ = model.calls[1]
    assert len(model.calls) == 2
    assert torch.equal(ids1, slots[:, :5]) and torch.equal(ids2, slots[:, 1:6])
    assert torch.equal(sh1, sigma) and torch.equal(sh2[:, :3], sigma[:, 1:]) and not sh2[:, 3].any()
    assert not torch.equal(s1, s2)
    assert torch.equal(ctx1, encoded[:, :4].flatten(1, 2))
    assert torch.equal(codec.last_encode, world.rgb8(first_estimate))
    expected_ctx2 = torch.cat((encoded[:, 1:4], world.rgb_float(codec.last_encode)[:, None]), dim=1)
    assert torch.equal(ctx2, expected_ctx2.flatten(1, 2)) and not ctx2.requires_grad

    single_model = Denoiser()
    single_value = trainer.backward_targets(single_model, codec, encoded, slots, sigma, timings,
                                            feedback=False, generator=generator())
    direct = Denoiser()
    direct_value = world.loss(direct, encoded[:, :4], encoded[:, 4], slots[:, :5],
                              generator=generator(), history_sigma=sigma)
    assert len(single_model.calls) == 1 and torch.equal(single_value, direct_value)
    direct_value.backward()
    assert torch.equal(single_model.bias.grad, direct.bias.grad)
    assert torch.equal(model.bias.grad, .5 * direct.bias.grad)
    assert model.second_bias.grad.isfinite() and model.second_bias.grad != 0

    s2 = s2[:, None, None, None]
    independent_prediction = model.second_bias.detach() * ctx2[:, -3:] + .27 * noisy2
    weight = (s2.square() + world.SIGMA_DATA ** 2) / (s2 * world.SIGMA_DATA).square()
    second_value = (weight * (independent_prediction - encoded[:, 5]).square()).mean()
    assert torch.equal(value, .5 * (direct_value.detach() + second_value))


def test_feedback_stop_screen_checks_both_bands_and_frame_one():
    from gamewm.scripts.vae96_feedback_check import compare

    control = {"h1_psnr": 30.0, "late_3s": {"free_mse": 1., "reset_mse": .1},
               "late_5s": {"free_mse": .5, "reset_mse": .1}}
    good = {"h1_psnr": 29.8, "late_3s": {"free_mse": .89, "reset_mse": .104},
            "late_5s": {"free_mse": .44, "reset_mse": .104}}
    assert compare(good, control)["passes_rollout_screen"]
    assert compare({**good, "h1_psnr": 29.7}, control)["passes_rollout_screen"]
    assert not compare({**good, "late_5s": {"free_mse": .44, "reset_mse": .094}}, control)["passes_rollout_screen"]
    perfect = {"h1_psnr": 120., **{k: {"free_mse": 0., "reset_mse": 0.} for k in ("late_3s", "late_5s")}}
    assert not compare(perfect, perfect)["passes_rollout_screen"]
    worse = compare(good, perfect)
    assert worse["late_3s"]["free_ratio"] is None and not worse["passes_rollout_screen"]
    assert not compare({**good, "h1_psnr": 29.6}, control)["passes_rollout_screen"]
    assert not compare({**good, "late_3s": {"free_mse": .91, "reset_mse": .1}}, control)["passes_rollout_screen"]
    assert not compare({**good, "late_5s": {"free_mse": .44, "reset_mse": .106}}, control)["passes_rollout_screen"]


def test_world_condition_uses_four_scaled_slot_features():
    model = world.VAEWorld96()
    observed = []
    handle = model.condition[0].register_forward_pre_hook(lambda _layer, inputs: observed.append(inputs[0]))
    sigma = torch.tensor([[0., .01, .05, .059]])
    with torch.no_grad():
        out = model.denoise(torch.zeros(1, 32, 16, 24), torch.zeros(1, 8, 16, 24),
                            torch.arange(5)[None], torch.tensor([.23]), sigma)
        default = model.denoise(torch.zeros(1, 32, 16, 24), torch.zeros(1, 8, 16, 24),
                                torch.arange(5)[None], torch.tensor([.23]))
    handle.remove()
    assert torch.equal(observed[0][:, :288], observed[1][:, :288])
    assert torch.equal(observed[0][:, 288:], torch.log1p(sigma / .06))
    assert not observed[1][:, 288:].any()
    assert torch.isfinite(out).all() and torch.equal(out, default)
