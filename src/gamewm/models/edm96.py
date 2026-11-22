"""Five-slot / history-sigma adapter around the vendored DIAMOND model (pin 5bcd159).

Vendored code is unmodified in third_party/diamond/. This module:
  * replaces InnerModel.act_emb (4x48=192) with a 5-slot ordered adapter (5*48 -> 192),
  * adds a history-noise-sigma embedding into the upstream conditioning path,
  * subclasses Denoiser so the training forward slices n+1 = 5 actions per window and receives
    sigma_hist, while keeping upstream EDM preconditioning / quantization / feedback substitution.
"""
import os
import sys

import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.abspath(__file__))
_TP = os.path.abspath(os.path.join(_HERE, "..", "..", "third_party", "diamond"))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _TP)

from third_party.diamond.blocks import UNet, GroupNorm  # noqa: E402
from third_party.diamond.diffusion.inner_model import InnerModel, InnerModelConfig  # noqa: E402
from third_party.diamond.diffusion.denoiser import Denoiser  # noqa: E402

SLOTS = 5
EMB_PER_SLOT = 48
COND = 192


class FiveSlotActionEmbedding(nn.Module):
    """Ordered 5-slot action embedding: concat(emb(a[t-4..t])) -> 240 -> 192."""

    def __init__(self, num_actions=12, emb_per_slot=EMB_PER_SLOT, cond=COND):
        super().__init__()
        self.emb = nn.Embedding(num_actions, emb_per_slot)
        self.proj = nn.Linear(SLOTS * emb_per_slot, cond)

    def forward(self, act):
        if act.shape[1] != SLOTS:
            raise ValueError("expected %d action slots, got %d" % (SLOTS, act.shape[1]))
        return self.proj(self.emb(act).flatten(1))


class FiveSlotInnerModel(InnerModel):
    def __init__(self, cfg: InnerModelConfig, hist_sigma_mlp=True):
        super().__init__(cfg)
        self.act_emb = FiveSlotActionEmbedding(cfg.num_actions, cond=cfg.cond_channels)
        self.hist_emb = None
        if hist_sigma_mlp:
            self.hist_emb = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, cfg.cond_channels))

    def cond_vector(self, c_noise, act, sigma_hist=None):
        cond = self.noise_emb(c_noise) + self.act_emb(act)
        if self.hist_emb is not None and sigma_hist is not None:
            sh = torch.log1p(sigma_hist.reshape(-1, 1) / 0.06)
            cond = cond + self.hist_emb(sh)
        return self.cond_proj(cond)

    def forward(self, noisy_next_obs, c_noise, obs, act, sigma_hist=None):
        cond = self.cond_vector(c_noise, act, sigma_hist)
        x = self.conv_in(torch.cat((obs, noisy_next_obs), dim=1))
        x, _, _ = self.unet(x, cond)
        x = self.conv_out(torch.nn.functional.silu(self.norm_out(x)))
        return x


class FiveSlotDenoiser(Denoiser):
    """Denoiser with n+1 action slots and history sigma; upstream math otherwise unchanged."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.inner_model = FiveSlotInnerModel(cfg.inner_model)

    def compute_model_output(self, noisy_next_obs, obs, act, cs, sigma_hist=None):
        rescaled_obs = obs / self.cfg.sigma_data
        rescaled_noise = noisy_next_obs * cs.c_in
        return self.inner_model(rescaled_noise, cs.c_noise, rescaled_obs, act, sigma_hist)

    def loss_and_logs(self, obs, act, mask_padding, sigma_hist=None):
        """Simplified single-window EDM loss using upstream preconditioners (5 slots)."""
        n = self.cfg.inner_model.num_steps_conditioning
        b, t, c, h, w = obs.shape
        seq = t - n
        all_obs = obs.clone()
        loss = 0.0
        for i in range(seq):
            ctx = all_obs[:, i:n + i].reshape(b, n * c, h, w)
            nxt = all_obs[:, n + i]
            a = act[:, i:i + n + 1]
            m = mask_padding[:, n + i]
            sigma = self.sample_sigma_training(b, self.device)
            noisy = self.apply_noise(nxt, sigma, self.cfg.sigma_offset_noise)
            cs = self.compute_conditioners(sigma)
            sh = sigma_hist
            out = self.compute_model_output(noisy, ctx, a, cs, sh)
            target = (nxt - cs.c_skip * noisy) / cs.c_out
            loss = loss + torch.nn.functional.mse_loss(out[m], target[m])
            with torch.no_grad():
                d = self.wrap_model_output(noisy, out, cs)
                all_obs[:, n + i] = d
        return loss


def build_denoiser(cfg, device="cuda"):
    d = FiveSlotDenoiser(cfg).to(device)
    return d
