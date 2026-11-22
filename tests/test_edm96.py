import torch
import pytest
from third_party.diamond.diffusion.inner_model import InnerModelConfig
from third_party.diamond.diffusion.denoiser import DenoiserConfig
from gamewm.models.edm96 import FiveSlotInnerModel, FiveSlotDenoiser, SLOTS

CFG = InnerModelConfig(img_channels=3, num_steps_conditioning=4, cond_channels=192,
                       depths=[1, 1, 2, 2], channels=[32, 64, 96, 128],
                       attn_depths=[0, 0, 0, 0], num_actions=12)


def test_five_slot_param_count_and_shapes():
    m = FiveSlotInnerModel(CFG)
    n = sum(p.numel() for p in m.parameters())
    assert 5.5e6 < n < 6.0e6, n
    obs = torch.zeros(2, 12, 64, 96)
    noisy = torch.zeros(2, 3, 64, 96)
    act = torch.zeros(2, SLOTS, dtype=torch.long)
    sig = torch.zeros(2)
    out = m(noisy, torch.zeros(2), obs, act, sig)
    assert out.shape == (2, 3, 64, 96)


def test_conditioning_reacts_to_target_and_slot_order():
    m = FiveSlotInnerModel(CFG)
    c = torch.zeros(2)
    a1 = torch.tensor([[0, 0, 0, 0, 1], [0, 0, 0, 0, 1]])
    a2 = torch.tensor([[0, 0, 0, 0, 2], [0, 0, 0, 0, 2]])
    a3 = torch.tensor([[1, 0, 0, 0, 1], [1, 0, 0, 0, 1]])
    c1 = m.cond_vector(c, a1)
    c2 = m.cond_vector(c, a2)
    c3 = m.cond_vector(c, a3)
    assert not torch.allclose(c1, c2)
    assert not torch.allclose(c1, c3)


def test_denoiser_requires_five_slots():
    cfg = DenoiserConfig(inner_model=CFG, sigma_data=0.5, sigma_offset_noise=0.3)
    d = FiveSlotDenoiser(cfg)
    d.setup_training(type("S", (), {"loc": -0.4, "scale": 1.2, "sigma_min": 0.002,
                                    "sigma_max": 20})())
    obs = torch.zeros(2, 5, 3, 64, 96)
    act = torch.zeros(2, 4, dtype=torch.long)  # too few slots -> adapter rejects
    mask = torch.ones(2, 5, dtype=torch.bool)
    with pytest.raises(ValueError):
        d.loss_and_logs(obs, act, mask)


def test_stability_reset_points_are_relative_to_rollout_start(monkeypatch):
    """Resets must fire at i=32/i=64 (relative), not at absolute frame indices.

    A context-amplifying stub sampler makes the free arm drift and the reset arm recover, so the
    late-band free/reset ratio must exceed 1 and the two arms must differ.
    """
    import numpy as np
    import torch
    from gamewm.scripts import edm96_eval

    def fake_sample(model, sampler, obs, act, noise_seed=None):
        # deterministic, context dependent: repeats the last context frame with drift
        return (obs[:, -1] * 0.9) + 0.05

    monkeypatch.setattr(edm96_eval, "sample_next_frame", fake_sample)
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 255, size=(160, 64, 96, 3), dtype=np.uint8)
    actions = np.zeros(160, np.int64)
    model = torch.nn.Linear(1, 1)          # only used for .parameters() device
    start = 50                             # absolute 32/64 are behind us: only relative works
    out = edm96_eval.run_stability(model, None, frames, actions, start, 80, 3)
    assert out["mse_free_33_48"] > out["mse_reset_33_48"]
    assert out["free_over_reset_33_48"] > 1.0
    assert out["mse_free_0_16"] == out["mse_reset_0_16"]   # identical before the first reset
    assert set(out) >= {"mse_free_65_80", "free_over_reset_65_80"}
