"""Goal v8 residual DiT and shared deployment sampler."""
import math
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from gamewm.models.residual96_codec import ResidualCodec, rgb_float, rgb8

WIDTH = 384
HEADS = 6
HEAD_WIDTH = 64
TOKENS = 384
PARAMETERS = 31_287_280
SIGMA_DATA = 0.5
RHO = 5
SIGMAS = (5.0, 1.291684, 0.200739, 0.01, 0.0)
KIND = "residual96_world"


def require_cuda():
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Goal v8 requires exactly one visible CUDA GPU")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Goal v8 requires native CUDA BF16 and fused Flash SDPA")
    torch.set_float32_matmul_precision("highest")


def positions():
    positions = []
    frequencies = 10000 ** (-torch.arange(WIDTH // 4, dtype=torch.float32) / (WIDTH // 4))
    for coordinate in torch.meshgrid(torch.arange(16), torch.arange(24), indexing="ij"):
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


class ResidualWorld96(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(60, WIDTH, 4, stride=2, padding=1)
        self.actions = nn.Embedding(12, 32)
        self.condition = nn.Sequential(nn.Linear(288, WIDTH), nn.SiLU(), nn.Linear(WIDTH, 64))
        self.blocks = nn.ModuleList(Block() for _ in range(16))
        self.norm = nn.LayerNorm(WIDTH)
        self.readout = nn.Linear(WIDTH, 48)
        self.register_buffer("position", positions(), persistent=False)
        # Fixed, reproducible logarithmic Fourier bands, with no learned frequencies.
        self.register_buffer("frequencies", torch.logspace(0, 2, 64) * (2 * math.pi), persistent=False)
        if sum(p.numel() for p in self.parameters()) != PARAMETERS:
            raise RuntimeError("Goal v8 parameter count mismatch")

    @staticmethod
    def context(frames):
        return F.pixel_unshuffle(rgb_float(frames).flatten(0, 1), 2).reshape(-1, 48, 32, 48)

    def raw(self, context, residual, slots, sigma):
        phase = (sigma.log() / 4)[:, None] * self.frequencies
        condition = self.condition(torch.cat((self.actions(slots).flatten(1), phase.sin(), phase.cos()), -1))
        x = self.patch(torch.cat((context, residual), dim=1).contiguous(memory_format=torch.channels_last))
        x = x.flatten(2).transpose(1, 2)
        x = x + self.position.to(x.dtype)
        for block in self.blocks:
            x = block(x, condition)
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = F.layer_norm(x, (WIDTH,), self.norm.weight.to(x.dtype), self.norm.bias.to(x.dtype))
        x = self.readout(x).transpose(1, 2).reshape(-1, 48, 16, 24)
        return F.pixel_shuffle(x, 2)

    def denoise(self, context, noisy, slots, sigma):
        variance = sigma.square() + SIGMA_DATA ** 2
        c_in = variance.rsqrt()[:, None, None, None]
        c_skip = (SIGMA_DATA ** 2 / variance)[:, None, None, None]
        c_out = (sigma * SIGMA_DATA)[:, None, None, None] * c_in
        raw = self.raw(context, c_in * noisy, slots, sigma)
        return c_skip * noisy + c_out * raw.float()


def model_compute():
    # A fallback kernel changes both memory use and the deadline forecast.
    return sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast("cuda", dtype=torch.bfloat16)


def training_sigma(count, device, generator=None):
    # Inverse-CDF sampling keeps the continuous part truly truncated.
    std = math.sqrt(2)
    lo = 0.5 * (1 + math.erf((math.log(0.01) + 1.2) / (1.2 * std)))
    hi = 0.5 * (1 + math.erf((math.log(5) + 1.2) / (1.2 * std)))
    u, mixture = torch.rand((2, count), device=device, generator=generator)
    normal = std * torch.erfinv(2 * (lo + (hi - lo) * u) - 1)
    return torch.where(mixture < 0.1, 5.0, (-1.2 + 1.2 * normal).exp().clamp(0.01, 5.0))


def loss(model, codec, history, target, slots, generator=None):
    clean = codec.encode(target, history[:, -1])
    sigma = training_sigma(len(target), target.device, generator)
    sigma_image = sigma[:, None, None, None]
    noisy = clean + sigma_image * torch.randn(clean.shape, device=clean.device, generator=generator)
    sdpa, amp = model_compute()
    with sdpa, amp:
        estimate = model.denoise(model.context(history), noisy, slots, sigma)
    weight = (sigma_image.square() + SIGMA_DATA ** 2) / (sigma_image * SIGMA_DATA).square()
    return (weight * (estimate - clean).square()).mean()


def integrate(denoise, x):
    """Heun on each positive interval and Euler to zero, using exactly seven denoises."""
    for sigma, following in zip(SIGMAS, SIGMAS[1:]):
        derivative = (x - denoise(x, sigma)) / sigma
        dt = following - sigma
        euler = x + dt * derivative
        if following:
            next_derivative = (euler - denoise(euler, following)) / following
            x = x + (dt / 2) * (derivative + next_derivative)
        else:
            x = euler
    return x


@torch.no_grad()
def next_frame(model, codec, history, slots, generator=None):
    if history.dtype != torch.uint8 or history.shape[1:] != (4, 3, 64, 96):
        raise ValueError("Sampler requires four RGB8 96x64 context frames per example")
    if slots.shape != (len(history), 5) or slots.dtype != torch.int64:
        raise ValueError("Sampler requires five aligned int64 destination IDs per example")
    if history.device.type != "cuda":
        raise RuntimeError("Goal v8 sampling requires CUDA BF16 and fused Flash SDPA")
    context = model.context(history)
    noise = torch.randn((len(history), 12, 32, 48), device=history.device, generator=generator)
    sdpa, amp = model_compute()
    with sdpa, amp:
        result = integrate(lambda x, s: model.denoise(
            context, x, slots, x.new_full((len(x),), s)), noise * SIGMAS[0])
    return codec.decode(result, history[:, -1])


def load_world(path):
    require_cuda()
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("kind") != KIND:
        raise ValueError(f"{path} is not a goal v8 world checkpoint")
    codec = ResidualCodec(**state["codec"]).cuda()
    model = ResidualWorld96().eval()
    model.load_state_dict(state["ema"])
    return model.cuda(), codec, state["step"]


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

    def next(self, obs, slots, noise_seed=0, steps=4):
        if steps != 4:
            raise ValueError("Goal v8 uses four fixed intervals")
        generator = torch.Generator(device=obs.device).manual_seed(int(noise_seed))
        with self.guard.burst():
            return rgb_float(next_frame(self.model, self.codec, rgb8(obs), slots, generator))
