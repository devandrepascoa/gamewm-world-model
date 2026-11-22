"""Five-slot / history-sigma adapter around the vendored DIAMOND model (pin 5bcd159).

Vendored code is unmodified in ``third_party/diamond/``. This module:

  * replaces ``InnerModel.act_emb`` (4x48=192) with a 5-slot ordered adapter (5*48 -> 192),
  * adds a history-noise-sigma embedding into the upstream conditioning path,
  * subclasses ``Denoiser`` so the training forward slices ``n+1 = 5`` actions per window and
    receives ``sigma_hist``, while keeping upstream EDM preconditioning / quantization /
    feedback substitution,
  * exposes the shared model / sampler / training-sigma configs and the uint8 round-trip helper
    used by the trainer, the generated-history branch and the playable demo.

Alignment (plan v8 §3): ``prod_act[j]`` is the action producing frame ``j`` (= ``a[j-1]``). A
window with context frames ``s..s+3`` and target ``s+4`` therefore uses the five slots
``a[s-1..s+3]``; a 6-frame window (targets ``s+4, s+5``) uses ``a[s-1..s+4]``.

History sigma (plan v8 §4/§10.2): ``sigma_hist`` is a per-window (or per-step) scalar in
``[0, 0.06]``. ``None`` is interpreted as ``sigma_hist = 0`` so the sampler / eval code path
(upstream ``Denoiser.denoise``, which does not know about the adapter) conditions on the same
``MLP(log1p(0))`` embedding the trainer uses for clean windows.
"""
import os
import sys

import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))  # repo worktree root
_SRC = os.path.join(_ROOT, "src")
_TP = os.path.join(_ROOT, "third_party", "diamond")
# ``third_party/diamond`` must precede ``src`` on sys.path: the vendored denoiser does
# ``from data import Batch`` / ``from utils import LossAndLogs`` and relies on the shims that
# live next to it. ``src`` provides ``gamewm``; the repo root provides ``third_party``.
for _p in (_ROOT, _SRC, _TP):
    while _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

from third_party.diamond.blocks import UNet, GroupNorm  # noqa: E402,F401
from third_party.diamond.diffusion.inner_model import InnerModel, InnerModelConfig  # noqa: E402
from third_party.diamond.diffusion.denoiser import (  # noqa: E402
    Denoiser,
    DenoiserConfig,
    SigmaDistributionConfig,
)
from third_party.diamond.diffusion.diffusion_sampler import (  # noqa: E402
    DiffusionSampler,
    DiffusionSamplerConfig,
)

SLOTS = 5
EMB_PER_SLOT = 48
COND = 192
HISTORY_SIGMA_MAX = 0.06

#: Exact model used by the 96x64 / 16 Hz pilot (plan v8 §3).
DEFAULT_MODEL = dict(
    img_channels=3,
    num_steps_conditioning=4,
    cond_channels=COND,
    depths=[1, 1, 2, 2],
    channels=[32, 64, 96, 128],
    attn_depths=[0, 0, 0, 0],
    num_actions=12,
)
DEFAULT_DENOISER = dict(sigma_data=0.5, sigma_offset_noise=0.3)
#: Training-time sigma distribution (plan v8 §8.3).
DEFAULT_SIGMA_TRAINING = dict(loc=-0.4, scale=1.2, sigma_min=0.002, sigma_max=20.0)
#: Baseline sampler (3 Euler steps, terminal sigma=0). ``2`` is the alt setting.
DEFAULT_SAMPLER = dict(sigma_min=0.002, sigma_max=5.0, rho=7, order=1, s_churn=0.0)


class FiveSlotActionEmbedding(nn.Module):
    """Ordered 5-slot action embedding: concat(emb(a[t-4..t])) -> 240 -> 192."""

    def __init__(self, num_actions=12, emb_per_slot=EMB_PER_SLOT, cond=COND):
        super().__init__()
        self.emb = nn.Embedding(num_actions, emb_per_slot)
        self.proj = nn.Linear(SLOTS * emb_per_slot, cond)

    def forward(self, act):
        if act.ndim != 2 or act.shape[1] != SLOTS:
            raise ValueError("expected %d action slots, got %s" % (SLOTS, tuple(act.shape)))
        return self.proj(self.emb(act).flatten(1))


class FiveSlotInnerModel(InnerModel):
    def __init__(self, cfg: InnerModelConfig, hist_sigma_mlp=True):
        super().__init__(cfg)
        self.act_emb = FiveSlotActionEmbedding(cfg.num_actions, cond=cfg.cond_channels)
        self.hist_emb = None
        if hist_sigma_mlp:
            self.hist_emb = nn.Sequential(
                nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, cfg.cond_channels)
            )

    def cond_vector(self, c_noise, act, sigma_hist=None):
        cond = self.noise_emb(c_noise) + self.act_emb(act)
        if self.hist_emb is not None:
            if sigma_hist is None:
                # inference / clean windows: sigma_h = 0 (matches the trainer's 0 tensor path)
                sh = torch.zeros(act.shape[0], 1, device=act.device, dtype=cond.dtype)
            else:
                sh = sigma_hist.reshape(-1, 1).to(cond.device, cond.dtype)
                if sh.shape[0] != act.shape[0]:
                    raise ValueError("sigma_hist batch %d != act batch %d"
                                     % (sh.shape[0], act.shape[0]))
            cond = cond + self.hist_emb(torch.log1p(sh / HISTORY_SIGMA_MAX))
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

    def _sigma_hist_columns(self, sigma_hist, b, seq, device, dtype):
        """Normalise sigma_hist to a (b, seq) float tensor (``None`` -> zeros)."""
        if sigma_hist is None:
            return torch.zeros(b, seq, device=device, dtype=dtype)
        sh = torch.as_tensor(sigma_hist, device=device, dtype=dtype)
        if sh.ndim == 0:
            sh = sh.reshape(1, 1).expand(b, seq)
        elif sh.ndim == 1:
            if sh.shape[0] not in (b, seq):
                raise ValueError("sigma_hist 1-D length %d not in {(b=%d),(seq=%d)}"
                                 % (sh.shape[0], b, seq))
            if sh.shape[0] == b:
                sh = sh.reshape(b, 1).expand(b, seq)
            else:
                sh = sh.reshape(1, seq).expand(b, seq)
        elif sh.ndim == 2:
            if sh.shape != (b, seq):
                raise ValueError("sigma_hist shape %s != (b=%d, seq=%d)"
                                 % (tuple(sh.shape), b, seq))
        else:
            raise ValueError("sigma_hist must be scalar / (B,) / (B,seq); got ndim %d" % sh.ndim)
        return sh

    def loss_and_logs(self, obs, act, mask_padding=None, sigma_hist=None, return_logs=False):
        """EDM denoising loss over ``n+1``-action-slot windows.

        Args:
            obs: ``(B, n+seq, 3, H, W)`` float in ``[-1, 1]``. Use 5 frames for a plain window
                (4 context + 1 target) or 6 frames for a single-step feedback window (4 context
                + 2 targets; frame ``n`` becomes upstream's detached quantized feedback for the
                second step).
            act: ``(B, n+seq)`` int64 action slots aligned as ``a[s-1 .. s+seq+n-2]``.
            mask_padding: optional ``(B, n+seq)`` bool target mask (``True`` = supervise). ``None``
                supervises every target.
            sigma_hist: history-noise conditioning; scalar, ``(B,)`` (same for every target step)
                or ``(B, seq)`` per-step. ``None`` == clean history (``sigma_h = 0``). Any step
                whose context contains feedback / generated frames must use ``sigma_h = 0``.

        Returns:
            Scalar ``loss`` (a plain mean over target steps, matching upstream
            ``Denoiser.forward`` — no sigma weighting; the EDM preconditioning already carries
            the weights).  With ``return_logs=True`` returns
            ``(loss, {"loss_denoising": tensor, "n_steps": seq, "step_losses": tensor})``.
        """
        n = self.cfg.inner_model.num_steps_conditioning
        if obs.ndim != 5:
            raise ValueError("obs must be (B,T,C,H,W), got %s" % (tuple(obs.shape),))
        b, t, c, h, w = obs.shape
        seq = t - n
        if seq < 1:
            raise ValueError("need at least %d frames (4 context + 1 target), got %d" % (n + 1, t))
        if act.ndim != 2 or act.shape != (b, t):
            raise ValueError("act must be (B,%d) action slots, got %s"
                             % (t, tuple(act.shape)))
        if mask_padding is not None and tuple(mask_padding.shape) != (b, t):
            raise ValueError("mask_padding must be (B,%d), got %s"
                             % (t, tuple(mask_padding.shape)))
        sh = self._sigma_hist_columns(sigma_hist, b, seq, self.device, obs.dtype)

        all_obs = obs.clone()
        total = torch.zeros((), device=self.device, dtype=torch.float32)
        per_step = []
        for i in range(seq):
            ctx = all_obs[:, i:n + i].reshape(b, n * c, h, w)
            a = act[:, i:i + n + 1]
            target = all_obs[:, n + i]
            sigma = self.sample_sigma_training(b, self.device)
            noisy = self.apply_noise(target, sigma, self.cfg.sigma_offset_noise)
            cs = self.compute_conditioners(sigma)
            out = self.compute_model_output(noisy, ctx, a, cs, sh[:, i])
            pred_target = (target - cs.c_skip * noisy) / cs.c_out
            if mask_padding is None:
                m = torch.ones(b, dtype=torch.bool, device=self.device)
            else:
                m = mask_padding[:, n + i].to(device=self.device, dtype=torch.bool)
            if not bool(m.any()):
                step_loss = torch.zeros((), device=self.device, dtype=torch.float32)
            else:
                step_loss = torch.nn.functional.mse_loss(out[m], pred_target[m])
            total = total + step_loss.float()
            per_step.append(step_loss.detach().float())
            with torch.no_grad():
                d = self.wrap_model_output(noisy, out, cs)
                all_obs[:, n + i] = d
        loss = total / seq
        if return_logs:
            return loss, {"loss_denoising": loss.detach(), "n_steps": seq,
                          "step_losses": torch.stack(per_step).cpu()}
        return loss


def make_inner_config(model_cfg=None, **overrides) -> InnerModelConfig:
    base = dict(DEFAULT_MODEL)
    if model_cfg:
        base.update({k: v for k, v in model_cfg.items() if k in DEFAULT_MODEL})
    base.update(overrides)
    for key in ("depths", "channels", "attn_depths"):
        base[key] = list(base[key])
    return InnerModelConfig(**base)


def make_denoiser_config(model_cfg=None, **overrides) -> DenoiserConfig:
    model = dict(DEFAULT_MODEL)
    if model_cfg:
        model.update({k: v for k, v in model_cfg.items() if k in DEFAULT_MODEL})
    den = dict(DEFAULT_DENOISER)
    if model_cfg:
        den.update({k: v for k, v in model_cfg.items() if k in DEFAULT_DENOISER})
    den.update({k: v for k, v in overrides.items() if k in DEFAULT_DENOISER})
    return DenoiserConfig(inner_model=make_inner_config(model), **den)


def make_sigma_training_config(cfg=None) -> SigmaDistributionConfig:
    base = dict(DEFAULT_SIGMA_TRAINING)
    if cfg:
        base.update({k: v for k, v in cfg.items() if k in DEFAULT_SIGMA_TRAINING})
    return SigmaDistributionConfig(**base)


def make_sampler_config(steps=3, **overrides) -> DiffusionSamplerConfig:
    base = dict(DEFAULT_SAMPLER)
    base.update({k: v for k, v in overrides.items() if k in DEFAULT_SAMPLER})
    return DiffusionSamplerConfig(num_steps_denoising=int(steps), **base)


def build_denoiser(cfg=None, device=None) -> FiveSlotDenoiser:
    """Build the adapter model from a ``DenoiserConfig`` or from the default 96x64 model."""
    cfg = cfg or make_denoiser_config()
    model = FiveSlotDenoiser(cfg)
    if device is not None:
        model = model.to(device)
    return model


def build_sampler(denoiser, steps=3) -> DiffusionSampler:
    return DiffusionSampler(denoiser, make_sampler_config(steps))


def quantize_uint8(x: torch.Tensor) -> torch.Tensor:
    """Exact upstream ``wrap_model_output`` quantisation round-trip, returns float in [-1, 1]."""
    return x.clamp(-1, 1).add(1).div(2).mul(255).byte().div(255).mul(2).sub(1)


def to_uint8(x: torch.Tensor) -> torch.Tensor:
    """Float in [-1, 1] -> uint8 in [0, 255] (same truncating quantiser as upstream)."""
    return x.clamp(-1, 1).add(1).div(2).mul(255).to(torch.uint8)


def from_uint8(u: torch.Tensor) -> torch.Tensor:
    """uint8 in [0, 255] -> float in [-1, 1] (exact inverse of :func:`to_uint8`)."""
    return u.to(torch.float32).div(255).mul(2).sub(1)


@torch.no_grad()
def sample_next_frame(denoiser, sampler, obs, act, noise_seed=None):
    """Sample the next frame with the vendored upstream ``DiffusionSampler``.

    Args:
        denoiser: :class:`FiveSlotDenoiser` (eval mode expected).
        sampler: ``DiffusionSampler`` built by :func:`build_sampler`.
        obs: ``(B, 4, 3, H, W)`` context frames in ``[-1, 1]``.
        act: ``(B, 5)`` slots ``a[s-1 .. s+3]`` (produces context frames + current outgoing).
        noise_seed: optional int; the sampler's unit-Gaussian initial ``x`` is drawn from a
            forked RNG seeded with this value (same actual ``x`` for 2-step and 3-step runs),
            leaving the global RNG stream untouched.

    Returns:
        ``(B, 3, H, W)`` float in ``[-1, 1]``, clamped and uint8-quantised exactly like the
        training feedback substitution.
    """
    if act.ndim != 2 or act.shape[1] != SLOTS:
        raise ValueError("expected %d action slots, got %s" % (SLOTS, tuple(act.shape)))
    dev = obs.device
    cuda_devices = [dev.index or 0] if dev.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices):
        if noise_seed is not None:
            torch.manual_seed(int(noise_seed) & 0x7FFFFFFF)
        x, _trajectory = sampler.sample(obs, act)
    return quantize_uint8(x)
