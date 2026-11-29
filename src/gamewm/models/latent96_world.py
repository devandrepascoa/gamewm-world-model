"""Factorized space/time EDM transformer. Action slots name destination frames."""
import math
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F

from gamewm.models.latent96_tokenizer import Tokenizer96, from_uint8, to_uint8

FRAMES = 5
SIGMA_DATA = 0.5
ACTIONS = 12


def fourier(x, size):
    frequencies = torch.exp(
        torch.arange(size // 2, device=x.device) * (-math.log(10000) / (size // 2))
    )
    angle = x.float().unsqueeze(-1) * frequencies
    return torch.cat((angle.sin(), angle.cos()), dim=-1)


class ConditionedBlock(nn.Module):
    def __init__(self, width, heads, temporal):
        super().__init__()
        self.heads = heads
        self.temporal = temporal
        self.norm_attn = nn.LayerNorm(width, elementwise_affine=False)
        self.norm_mlp = nn.LayerNorm(width, elementwise_affine=False)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def attention(self, x):
        q, k, v = self.qkv(x).unflatten(-1, (3, self.heads, -1)).permute(2, 0, 3, 1, 4).unbind(0)
        result = F.scaled_dot_product_attention(q, k, v, is_causal=self.temporal)
        return self.proj(result.transpose(1, 2).flatten(-2))

    def forward(self, x, cond):
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = (
            self.modulation(cond).to(x.dtype).unsqueeze(2).chunk(6, dim=-1)
        )
        h = self.norm_attn(x) * (1 + scale_a) + shift_a
        if self.temporal:
            h = self.attention(h.transpose(1, 2).flatten(0, 1))
            h = h.unflatten(0, (x.shape[0], x.shape[2])).transpose(1, 2)
        else:
            h = self.attention(h.flatten(0, 1)).unflatten(0, x.shape[:2])
        x = x + gate_a * h
        return x + gate_m * self.mlp(self.norm_mlp(x) * (1 + scale_m) + shift_m)


class LatentWorld96(nn.Module):
    patch = 4

    def __init__(self, width=160, depth=6, heads=5):
        super().__init__()
        if width % 4 or width % heads or depth < 2:
            raise ValueError("width must divide into four position bands and into heads; depth >= 2")
        rows, cols = Tokenizer96.height // self.patch, Tokenizer96.width // self.patch
        self.grid = (rows, cols)
        features = Tokenizer96.channels * self.patch ** 2
        self.patch_in = nn.Linear(features, width)
        self.patch_out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, features))
        self.action = nn.Embedding(ACTIONS, width)
        self.noise = nn.Sequential(nn.Linear(width + 1, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(
            ConditionedBlock(width, heads, temporal=i % 2 == 1) for i in range(depth)
        )
        ys, xs = torch.meshgrid(torch.arange(rows), torch.arange(cols), indexing="ij")
        spatial = torch.cat((fourier(ys.flatten(), width // 2), fourier(xs.flatten(), width // 2)), -1)
        temporal = fourier(torch.arange(FRAMES), width)
        self.register_buffer("position", spatial[None, None] + temporal[None, :, None])

    def patchify(self, x):
        b, t, c, _, _ = x.shape
        rows, cols = self.grid
        p = self.patch
        return x.reshape(b, t, c, rows, p, cols, p).permute(0, 1, 3, 5, 2, 4, 6).flatten(2, 3).flatten(3)

    def unpatchify(self, x):
        b, t = x.shape[:2]
        rows, cols = self.grid
        p = self.patch
        x = x.reshape(b, t, rows, cols, Tokenizer96.channels, p, p)
        return x.permute(0, 1, 4, 2, 5, 3, 6).reshape(
            b, t, Tokenizer96.channels, rows * p, cols * p
        )

    def forward(self, scaled, sigma, actions):
        embedding = fourier(sigma.clamp_min(0.002).log() / 4, self.action.embedding_dim)
        cond = self.action(actions) + self.noise(
            torch.cat((embedding, (sigma == 0).float().unsqueeze(-1)), dim=-1)
        )
        x = self.patch_in(self.patchify(scaled))
        x = x + self.position.to(x.dtype)
        for block in self.blocks:
            x = block(x, cond)
        return self.unpatchify(self.patch_out(x))

    def raw(self, noisy, sigma, actions):
        denominator = torch.hypot(sigma.float(), torch.full_like(sigma, SIGMA_DATA))
        broadcast = (..., None, None, None)
        return self(noisy / denominator[broadcast], sigma, actions).float(), denominator[broadcast]

    def denoise(self, noisy, sigma, actions):
        prediction, denominator = self.raw(noisy, sigma, actions)
        s = sigma[..., None, None, None]
        return (SIGMA_DATA / denominator).square() * noisy + (s * SIGMA_DATA / denominator) * prediction


def edm_loss(model, clean, actions):
    shape = clean.shape[:2]
    device = clean.device
    full = torch.rand((shape[0], 1), device=device) < 0.15
    independent = (torch.randn(shape, device=device) * 1.2 - 0.4).exp().clamp_min(0.002)
    history = torch.rand((shape[0], FRAMES - 1), device=device) * 0.06
    history = history * (torch.rand_like(history) >= 0.5)
    sigma = torch.where(full, independent, torch.cat((history, independent[:, -1:]), dim=1))
    epsilon = torch.randn_like(clean)
    s = sigma[..., None, None, None]
    prediction, denominator = model.raw(clean + s * epsilon, sigma, actions)
    # Algebraic EDM weighted target avoids subtracting near-identical tensors at small sigma.
    target = (s / (SIGMA_DATA * denominator)) * clean - (SIGMA_DATA / denominator) * epsilon
    slot_loss = (prediction - target).square().mean(dim=(2, 3, 4))
    per_window = torch.where(full.squeeze(-1), slot_loss.mean(1), slot_loss[:, -1])
    return per_window.mean()


def euler_schedule():
    high, low, rho = 5.0, 0.002, 7
    middle = ((high ** (1 / rho) + low ** (1 / rho)) / 2) ** rho
    return high, middle, low, 0.0


@torch.inference_mode()
def next_frame(model, tokenizer, context, actions, *, generator=None, noise=None,
               history_latents=None):
    """Return (B,3,64,96) uint8. Context is (B,4,3,64,96) uint8."""
    if context.dtype != torch.uint8 or tuple(context.shape[1:]) != (4, 3, 64, 96):
        raise ValueError("context must be uint8 with four native RGB frames")
    if tuple(actions.shape) != (len(context), FRAMES) or actions.dtype != torch.long:
        raise ValueError("actions must contain five destination IDs per window as int64")
    # The rollout supplies a cache that contains only encodings of uint8 feedback.
    history = history_latents
    if history is None:
        history = tokenizer.encode_video(from_uint8(context))
    times = euler_schedule()
    if noise is None:
        noise = torch.randn(history[:, -1].shape, device=context.device, generator=generator)
    current = times[0] * noise
    sigma = history.new_zeros((history.shape[0], FRAMES))
    for start, end in zip(times, times[1:]):
        sigma[:, -1] = start
        state = torch.cat((history, current[:, None]), dim=1)
        denoised = model.denoise(state, sigma, actions)[:, -1]
        current = current + ((end - start) / start) * (current - denoised)
    return to_uint8(tokenizer.decode(current))


@torch.inference_mode()
def rollout(model, tokenizer, context, actions, *, generator=None, before_step=None, amp=None):
    """Actions contain four seed slots followed by one destination slot per output."""
    if actions.ndim != 2 or actions.shape[1] < FRAMES:
        raise ValueError("rollout needs at least one destination action after the four seed slots")
    amp = amp or nullcontext
    if before_step:
        before_step()
    with amp():
        history = tokenizer.encode_video(from_uint8(context))
    predictions = []
    for offset in range(actions.shape[1] - 4):
        if before_step:
            before_step()
        with amp():
            pixels = next_frame(
                model, tokenizer, context, actions[:, offset:offset + FRAMES],
                history_latents=history, generator=generator,
            )
            predictions.append(pixels)
            context = torch.cat((context[:, 1:], pixels[:, None]), dim=1)
            feedback = tokenizer.encode(from_uint8(pixels))
            history = torch.cat((history[:, 1:], feedback[:, None]), dim=1)
    return torch.stack(predictions, dim=1)


def load_for_play(world_path, tokenizer_path, device="cuda"):
    """Load a paired world EMA and tokenizer for next_frame() or rollout()."""
    import hashlib
    from pathlib import Path

    world = torch.load(world_path, map_location="cpu", weights_only=True)
    tokenizer_file = Path(tokenizer_path)
    digest = hashlib.sha256(tokenizer_file.read_bytes()).hexdigest()
    if world["kind"] != "latent96_world" or digest != world["tokenizer_sha256"]:
        raise ValueError("world checkpoint and tokenizer do not match")
    encoded = torch.load(tokenizer_file, map_location="cpu", weights_only=True)
    if encoded["kind"] != "latent96_tokenizer":
        raise ValueError("invalid tokenizer checkpoint kind")
    tokenizer, model = Tokenizer96(), LatentWorld96()
    tokenizer.load_state_dict(encoded["model"])
    model.load_state_dict(world["ema"])
    return (model.to(device).eval().requires_grad_(False),
            tokenizer.to(device, memory_format=torch.channels_last).eval().requires_grad_(False))
