"""Goal v9 absolute-latent denoiser and shared RGB8 sampler."""
import math
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from gamewm.models.residual96_codec import rgb_float, rgb8
from gamewm.models.residual96_world import SIGMA_DATA, SIGMAS, integrate, model_compute, require_cuda, training_sigma
from gamewm.models.vae96 import CHANNELS, SHAPE, VAE96

WIDTH, DEPTH, HEADS, HEAD_WIDTH = 512, 20, 8, 64
GRID_H, GRID_W = SHAPE[1] // 2, SHAPE[2] // 2
TOKENS = GRID_H * GRID_W
LEGACY_CONDITION, HISTORY_SLOTS = 288, 4
HISTORY_SIGMA_MAX = 0.06
PARAMETERS = 67_283_424
KIND = "vae96_world"
# One denoise at sigma 5 is the measured deployment path. Retain the original
# Heun schedule as a historical baseline and the Euler variants as probes.
DEPLOY_EVALUATIONS = 1
HEUN_EVALUATIONS = 7
EVALUATION_COUNTS = (1, 2, 3, HEUN_EVALUATIONS)
EULER_SIGMAS = {
    1: (SIGMAS[0], SIGMAS[-1]),
    2: (SIGMAS[0], SIGMAS[2], SIGMAS[-1]),
    3: (SIGMAS[0], SIGMAS[1], SIGMAS[2], SIGMAS[-1]),
}


def integrate_frame(denoise, x, evaluations):
    if evaluations == HEUN_EVALUATIONS:
        return integrate(denoise, x)
    try:
        schedule = EULER_SIGMAS[evaluations]
    except KeyError:
        raise ValueError(f"VAE96 sampler evaluations must be one of {EVALUATION_COUNTS}") from None
    for sigma, following in zip(schedule, schedule[1:]):
        estimate = denoise(x, sigma)
        if following == 0:
            return estimate
        x = torch.lerp(estimate, x, following / sigma)


def positions():
    positions = []
    frequencies = 10000 ** (-torch.arange(WIDTH // 4, dtype=torch.float32) / (WIDTH // 4))
    for coordinate in torch.meshgrid(torch.arange(GRID_H), torch.arange(GRID_W), indexing="ij"):
        phase = coordinate.reshape(-1, 1) * frequencies
        positions.extend((phase.sin(), phase.cos()))
    return torch.cat(positions, dim=-1)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn_norm = nn.LayerNorm(WIDTH, elementwise_affine=False)
        self.feed_norm = nn.LayerNorm(WIDTH, elementwise_affine=False)
        self.qkv = nn.Linear(WIDTH, WIDTH * 3)
        self.attn_out = nn.Linear(WIDTH, WIDTH)
        self.feed = nn.Sequential(nn.Linear(WIDTH, WIDTH * 4), nn.GELU(),
                                  nn.Linear(WIDTH * 4, WIDTH))
        self.adaln = nn.Linear(64, WIDTH * 6)
        nn.init.zeros_(self.adaln.weight)
        nn.init.zeros_(self.adaln.bias)

    def forward(self, x, condition):
        a_shift, a_scale, a_gate, f_shift, f_scale, f_gate = self.adaln(condition[:, None]).chunk(6, -1)
        with torch.autocast(device_type=x.device.type, enabled=False):
            h = torch.addcmul(a_shift, self.attn_norm(x), 1 + a_scale)
        q, k, v = self.qkv(h).reshape(x.shape[0], TOKENS, 3, HEADS, HEAD_WIDTH).permute(2, 0, 3, 1, 4)
        h = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape_as(x)
        x = torch.addcmul(x, a_gate, self.attn_out(h))
        with torch.autocast(device_type=x.device.type, enabled=False):
            h = torch.addcmul(f_shift, self.feed_norm(x), 1 + f_scale)
        return torch.addcmul(x, f_gate, self.feed(h))


class VAEWorld96(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(5 * CHANNELS, WIDTH, 2, stride=2)
        self.actions = nn.Embedding(12, 32)
        self.condition = nn.Sequential(nn.Linear(LEGACY_CONDITION + HISTORY_SLOTS, WIDTH), nn.SiLU(), nn.Linear(WIDTH, 64))
        with torch.no_grad():
            self.condition[0].weight[:, LEGACY_CONDITION:].zero_()
        self.blocks = nn.ModuleList(Block() for _ in range(DEPTH))
        self.norm = nn.LayerNorm(WIDTH)
        self.readout = nn.Linear(WIDTH, 4 * CHANNELS)
        self.register_buffer("position", positions(), persistent=False)
        self.register_buffer("frequencies", torch.logspace(0, 2, 64) * (2 * math.pi), persistent=False)
        if sum(p.numel() for p in self.parameters()) != PARAMETERS:
            raise RuntimeError("Goal v9 parameter count mismatch")

    def raw(self, context, target, slots, sigma, history_sigma=None):
        phase = (sigma.log() / 4)[:, None] * self.frequencies
        if history_sigma is None:
            history_sigma = sigma.new_zeros((len(sigma), HISTORY_SLOTS))
        # One monotone, dimensionless feature per slot. Zero means no injected noise.
        degradation = torch.log1p(history_sigma / HISTORY_SIGMA_MAX)
        condition = self.condition(torch.cat(
            (self.actions(slots).flatten(1), phase.sin(), phase.cos(), degradation), dim=-1))
        x = self.patch(torch.cat((context, target), dim=1).contiguous(memory_format=torch.channels_last))
        x = x.flatten(2).transpose(1, 2)
        x = x + self.position.to(x.dtype)
        for block in self.blocks:
            x = block(x, condition)
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = F.layer_norm(x, (WIDTH,), self.norm.weight.to(x.dtype), self.norm.bias.to(x.dtype))
        x = self.readout(x).transpose(1, 2).reshape(-1, 4 * CHANNELS, GRID_H, GRID_W)
        return F.pixel_shuffle(x, 2)

    def denoise(self, context, noisy, slots, sigma, history_sigma=None):
        variance = sigma.square() + SIGMA_DATA ** 2
        c_in = variance.rsqrt()[:, None, None, None]
        c_skip = (SIGMA_DATA ** 2 / variance)[:, None, None, None]
        c_out = (sigma * SIGMA_DATA)[:, None, None, None] * c_in
        raw = self.raw(context, c_in * noisy, slots, sigma, history_sigma)
        return c_skip * noisy + c_out * raw.float()


@torch.no_grad()
def encode_frames(codec, frames):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return codec.encode(frames.flatten(0, 1)).unflatten(0, frames.shape[:2])


def loss(model, context, clean, slots, generator=None, *, history_sigma=None, return_estimate=False):
    sigma = training_sigma(len(clean), clean.device, generator)
    sigma_image = sigma[:, None, None, None]
    noisy = clean + sigma_image * torch.randn(clean.shape, device=clean.device, generator=generator)
    sdpa, amp = model_compute()
    with sdpa, amp:
        estimate = model.denoise(context.flatten(1, 2), noisy, slots, sigma, history_sigma)
    weight = (sigma_image.square() + SIGMA_DATA ** 2) / (sigma_image * SIGMA_DATA).square()
    value = (weight * (estimate - clean).square()).mean()
    return (value, estimate.detach()) if return_estimate else value


@torch.no_grad()
def next_frame(model, codec, history, slots, generator=None, *, check_finite=False, evaluations=DEPLOY_EVALUATIONS):
    if history.dtype != torch.uint8 or history.shape[1:] != (4, 3, 64, 96):
        raise ValueError("Sampler requires four RGB8 96x64 context frames per example")
    if slots.shape != (len(history), 5) or slots.dtype != torch.int64:
        raise ValueError("Sampler requires five aligned int64 destination IDs per example")
    if history.device.type != "cuda":
        raise RuntimeError("Goal v9 sampling requires CUDA BF16 and fused Flash SDPA")
    return sample_latents(model, codec, encode_frames(codec, history), slots, generator,
                          check_finite=check_finite, evaluations=evaluations)


@torch.no_grad()
def sample_latents(model, codec, context, slots, generator=None, *, check_finite=False, evaluations=DEPLOY_EVALUATIONS):
    noise = torch.randn((len(context), *SHAPE), device=context.device, generator=generator)
    context = context.flatten(1, 2)
    sdpa, amp = model_compute()
    with sdpa, amp:
        result = integrate_frame(lambda x, s: model.denoise(
            context, x, slots, x.new_full((len(x),), s)), noise * SIGMAS[0], evaluations)
        return codec.decode(result, check_finite=True) if check_finite else codec.decode(result)


def pad_condition_weight(state):
    weight = state["condition.0.weight"]
    if weight.shape[1] == LEGACY_CONDITION:
        return {**state, "condition.0.weight": F.pad(weight, (0, HISTORY_SLOTS))}
    return state


def restore_world(state, device="cuda"):
    require_cuda()
    if state.get("kind") != KIND or torch.device(device).type != "cuda":
        raise ValueError("Expected a goal v9 world checkpoint and a CUDA device")
    model, codec = VAEWorld96(), VAE96()
    model.load_state_dict(pad_condition_weight(state["ema"]))
    codec.load_state_dict(state["codec"])
    return model.to(device).eval(), codec.to(device).eval().requires_grad_(False), state["step"]


def load_world(path):
    return restore_world(torch.load(path, map_location="cpu", weights_only=True))


@torch.no_grad()
def latency(model, codec, history, slots, guard, repeats=100):
    """Batch-one wall latency through RGB8 decode and synchronization."""
    generator = torch.Generator(device="cuda").manual_seed(808)
    times = []
    if len(history) != 1:
        raise ValueError("Latency measurement requires batch one")
    for i in range(10 + repeats):
        with guard.burst():
            start = perf_counter()
            next_frame(model, codec, history, slots, generator).cpu()
            torch.cuda.synchronize()
            elapsed = (perf_counter() - start) * 1000
        if i >= 10:
            times.append(elapsed)
    return {"batch1_p50_ms": float(np.percentile(times, 50)),
            "batch1_p95_ms": float(np.percentile(times, 95)),
            "batch1_p99_ms": float(np.percentile(times, 99)),
            "batch1_budget_ms": 62.5}


class EvaluationAdapter:
    """The existing paired evaluators' net.next interface, backed by RGB8 feedback."""
    kind = KIND

    def __init__(self, model, codec, step, guard):
        self.model, self.codec, self.step, self.guard = model, codec, step, guard

    def next(self, obs, slots, noise_seed=0, steps=None, *, evaluations=None):
        if steps is not None:
            if steps not in (3, 4) or evaluations is not None:
                raise ValueError("Legacy steps accepts 3 or 4 for Heun; use evaluations for sampler call counts")
            evaluations = HEUN_EVALUATIONS
        elif evaluations is None:
            evaluations = DEPLOY_EVALUATIONS
        generator = torch.Generator(device=obs.device).manual_seed(int(noise_seed))
        with self.guard.burst():
            return rgb_float(next_frame(self.model, self.codec, rgb8(obs), slots, generator, evaluations=evaluations))
