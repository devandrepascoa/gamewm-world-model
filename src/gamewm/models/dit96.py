"""Pixel-space diffusion-forcing transformer for 96x64 / 16 Hz (goal v6).

Frozen config (docs/goals/2026-11-29_06_df-transformer.md):

    5 frames at 96x64, non-overlapping 8x8 patches -> 96 tokens/frame, 480/window
    width 192, depth 8, 6 heads x 32, MLP 768, pre-LN, GELU, no dropout
    ALTERNATING blocks: S (within-frame over 96 patches) / T (same patch coordinate, causal)
    ~3.7 M params, shared conditioning (no per-block AdaLN)
    5 action ids a[s-1..s+3]; shared 192-D embedding added to every token of the DESTINATION frame
    per-frame sigma; EDM preconditioning with sigma_data 0.5

Why the pieces exist, relative to the retired EDM U-Net: that model had self-attention only in two mid
blocks (2.3 % of parameters) and no temporal attention at all, and it only ever saw pristine 4-frame
history. Here T-blocks give cross-frame attention, and the training mixture below feeds the model its
own deployment-like history (near-zero context noise) alongside fully noised windows.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

PATCH = 4      # 4x4 patches: 384 tokens/frame. 8x8 plateaued at 27.2 dB render with rising seams
FRAMES = 5
CTX = 4
HEIGHT, WIDTH = 64, 96
GRID_H, GRID_W = HEIGHT // PATCH, WIDTH // PATCH   # 8 x 12
TOKENS = GRID_H * GRID_W                            # 96
DIM = 192
DEPTH = 8
HEADS = 6
MLP = 768
NUM_ACTIONS = 12
SIGMA_DATA = 0.5
SIGMA_MIN, SIGMA_MAX = 0.002, 20.0


def sincos_2d(gh: int, gw: int, dim: int) -> torch.Tensor:
    """Fixed 2-D sin-cos table for a gh x gw patch grid (96 tokens here = 8 rows x 12 cols)."""
    assert dim % 4 == 0
    h, w = gh, gw
    omega = 1.0 / (10000 ** (torch.arange(dim // 4) / (dim // 4)))
    gy, gx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    gy = gy.reshape(-1, 1) * omega
    gx = gx.reshape(-1, 1) * omega
    return torch.cat([torch.sin(gy), torch.cos(gy), torch.sin(gx), torch.cos(gx)], dim=1).reshape(gh * gw, dim)


def sincos_1d(steps: int, dim: int) -> torch.Tensor:
    omega = 1.0 / (10000 ** (torch.arange(dim // 2) / (dim // 2)))
    t = torch.arange(steps).reshape(-1, 1) * omega
    return torch.cat([torch.sin(t), torch.cos(t)], dim=1)


class Mlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class ActionAdaLN(nn.Module):
    """Per-block, per-action scale/shift applied after the pre-attention LayerNorm.

    LeWM conditions every block on the action through AdaLN-Zero; this model previously injected one
    additive embedding at the input only. Zero-initialised, so a checkpoint trained without it is
    reproduced exactly at step 0, and the table is indexed by (block, destination action) because the
    action space here is 12 discrete ids.
    """

    def __init__(self, num_blocks, num_actions, dim):
        super().__init__()
        self.table = nn.Embedding(num_blocks * num_actions, 2 * dim)
        nn.init.zeros_(self.table.weight)
        self.num_actions = num_actions

    def forward(self, h, act, block_idx):
        """h (B, F, D) float; act (B, F) long; returns modulated h."""
        idx = block_idx * self.num_actions + act
        scale_shift = self.table(idx)                     # (B, F, 2D)
        scale, shift = scale_shift.chunk(2, dim=-1)
        if h.dim() == 4:                                  # (B, F, N, D): broadcast over tokens
            scale = scale.unsqueeze(2)
            shift = shift.unsqueeze(2)
        return h * (1 + scale) + shift


class SpatialBlock(nn.Module):
    """S: attention over the 96 patches of a single frame. No cross-frame mixing."""

    def __init__(self, dim=DIM, heads=HEADS, mlp=MLP):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, mlp)

    def forward(self, x, ada=None, act=None, block_idx=0):   # (B*F, T, D)
        if ada is not None:
            B = x.shape[0] // (act.shape[1] if act is not None else 1)
        h = self.norm1(x)
        if ada is not None and act is not None:
            bf, n, d = x.shape
            f = act.shape[1]
            hh = h.reshape(bf // f, f, n, d)
            hh = ada(hh, act, block_idx).reshape(bf, n, d)
            h = hh
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


class TemporalBlock(nn.Module):
    """T: attention at one patch coordinate across frames, strictly causal."""

    def __init__(self, dim=DIM, heads=HEADS, mlp=MLP, frames=FRAMES):
        super().__init__()
        self.frames = frames
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, mlp)
        self.register_buffer("mask", torch.ones(frames, frames, dtype=torch.bool).triu(1), persistent=False)

    def forward(self, x, ada=None, act=None, block_idx=0):   # (B*T, F, D)
        h = self.norm1(x)
        if ada is not None and act is not None:
            bt, f, d = x.shape
            n = bt // act.shape[0]
            hh = h.reshape(act.shape[0], n, f, d).permute(0, 2, 1, 3).reshape(act.shape[0], f, n, d)
            hh = ada(hh, act, block_idx)
            h = hh.permute(0, 2, 1, 3).reshape(bt, f, d) if False else hh.permute(0, 2, 1, 3).reshape(bt, f, d)
        x = x + self.attn(h, h, h, attn_mask=self.mask, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


class DiffForcingTransformer(nn.Module):
    def __init__(self, dim=DIM, depth=DEPTH, heads=HEADS, mlp=MLP,
                 frames=FRAMES, num_actions=NUM_ACTIONS, patch=PATCH):
        super().__init__()
        self.patch = patch
        self.frames = frames
        self.dim = dim
        self.embed = nn.Conv2d(3, dim, patch, stride=patch)
        self.register_buffer("pos_space", sincos_2d(GRID_H, GRID_W, dim), persistent=False)
        self.register_buffer("pos_time", torch.zeros(1, 1, 1), persistent=False)   # set below
        self.act_emb = nn.Embedding(num_actions, dim)
        # one shared conditioning MLP, applied per frame (no per-block AdaLN)
        self.sig_mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList(
            [SpatialBlock(dim, heads, mlp) if i % 2 == 0 else TemporalBlock(dim, heads, mlp, frames)
             for i in range(depth)])
        self.act_adaln = ActionAdaLN(depth, num_actions, dim)
        self.norm_out = nn.LayerNorm(dim, eps=1e-6)
        self.head = nn.Linear(dim, patch * patch * 3)
        self.depth = depth

    # ---- conditioning -------------------------------------------------
    @staticmethod
    def fourier_sigma(sigma, dim):
        half = dim // 2
        omega = 1.0 / (10000 ** (torch.arange(half, device=sigma.device) / half))
        a = (torch.log(sigma.clamp_min(SIGMA_MIN)) / 4.0).reshape(-1, 1) * omega
        return torch.cat([torch.cos(a), torch.sin(a)], dim=-1)

    def token_cond(self, sigma, act, clean):
        """Per-frame conditioning added to every token of that frame. sigma/act/clean: (B,F)."""
        s = self.fourier_sigma(sigma.reshape(-1), self.dim).reshape(sigma.shape[0], self.frames, self.dim)
        s = s + clean.reshape(clean.shape[0], self.frames, 1).to(s.dtype) * 0.0  # clean enters via sigma
        s = self.sig_mlp(s)
        return s + self.act_emb(act)

    # ---- forward ------------------------------------------------------
    def forward(self, x, sigma, act):
        """x (B,F,3,H,W) in [-1,1]; sigma (B,F); act (B,F) -> denoised x0 (B,F,3,H,W)."""
        B, F_, C, H, W = x.shape
        assert F_ == self.frames, (F_, self.frames)
        p = self.patch
        tok = self.embed(x.reshape(B * F_, C, H, W)).flatten(2).transpose(1, 2)  # (B*F, T, D)
        tok = tok + self.pos_space.to(tok.dtype)
        n = tok.shape[1]
        tok = tok.reshape(B, F_, n, self.dim)
        # temporal position: broadcast per frame
        tpos = sincos_1d(F_, self.dim).to(tok.device).to(tok.dtype)
        tok = tok + tpos.reshape(1, F_, 1, self.dim)
        # conditioning + action on the DESTINATION frame
        clean = (sigma <= SIGMA_MIN * 1.0001).to(tok.dtype)
        tok = tok + self.token_cond(sigma, act, clean).reshape(B, F_, 1, self.dim)
        # S and T blocks
        for bi, blk in enumerate(self.blocks):
            if isinstance(blk, SpatialBlock):
                tok = blk(tok.reshape(B * F_, n, self.dim), self.act_adaln, act, bi).reshape(B, F_, n, self.dim)
            else:
                tok = blk(tok.permute(0, 2, 1, 3).reshape(B * n, F_, self.dim), self.act_adaln, act, bi)
                tok = tok.reshape(B, n, F_, self.dim).permute(0, 2, 1, 3)
        out = self.head(self.norm_out(tok))                                     # (B,F,T,p*p*3)
        out = out.reshape(B, F_, n, p, p, C).permute(0, 1, 5, 2, 3, 4)
        out = out.reshape(B, F_, C, H // p, W // p, p, p).permute(0, 1, 2, 3, 5, 4, 6)
        return out.reshape(B, F_, C, H, W)

    # ---- EDM preconditioning ------------------------------------------
    def denoise(self, x, sigma, act):
        """EDM D(x; sigma) with sigma_data, using `x` as both input and skip."""
        s = sigma.reshape(sigma.shape[0], sigma.shape[1], 1, 1, 1)   # (B,F,1,1,1)
        sd = SIGMA_DATA
        c_skip = sd ** 2 / (s ** 2 + sd ** 2)
        c_out = s * sd / (s ** 2 + sd ** 2) ** 0.5
        c_in = 1.0 / (s ** 2 + sd ** 2) ** 0.5
        return c_skip * x + c_out * self.forward(c_in * x, sigma, act)


# ---------------------------------------------------------------------------
# training mixture: half fully noised, half deployment-like
# ---------------------------------------------------------------------------
def sample_sigma(rng_len, device, generator=None):
    """log-normal(-0.4, 1.2) clipped to [sigma_min, sigma_max]."""
    return torch.exp(torch.randn(rng_len, device=device, generator=generator) * 1.2 - 0.4).clamp(SIGMA_MIN, SIGMA_MAX)


def df_batch_loss(model, x, act, generator=None, clean_frac=0.625, hist_sigma_max=0.06):
    """Target-only diffusion-forcing loss with the review's history recipe.

    Every window supervises frame five and nothing else, so the loss weight lands where deployment
    needs it. History is clean with probability `clean_frac` (sigma exactly 0 on all four context
    frames); otherwise ONE sigma_h ~ U[0, hist_sigma_max] is drawn per window and applied to all four
    context frames, and that same sigma_h is supplied to each of the four context slots.
    """
    B, F_ = x.shape[0], x.shape[1]
    dev = x.device
    sig_t = torch.exp(torch.randn(B, device=dev, generator=generator) * 1.2 - 0.4).clamp(SIGMA_MIN, SIGMA_MAX)
    clean = torch.rand(B, device=dev, generator=generator) < float(clean_frac)
    hist = torch.zeros(B, F_ - 1, device=dev)
    dirty = ~clean
    if dirty.any():
        one = torch.rand(int(dirty.sum()), device=dev, generator=generator) * float(hist_sigma_max)
        hist[dirty] = one.reshape(-1, 1)
    sigma = torch.cat([hist, sig_t.reshape(B, 1)], dim=1)
    noise = torch.randn_like(x)
    noisy = (x + noise * sigma.reshape(B, F_, 1, 1, 1)).float()
    pred = model.denoise(noisy, sigma, act).float()
    x = x.float()
    w = (sig_t ** 2 + SIGMA_DATA ** 2) / (sig_t.clamp_min(SIGMA_MIN) * SIGMA_DATA) ** 2
    err = ((pred[:, -1] - x[:, -1]) ** 2).mean(dim=(1, 2, 3))
    return (w * err).mean(), {"sigma": sigma.detach(), "clean_frac": float(clean.float().mean())}


if __name__ == "__main__":
    torch.manual_seed(0)
    m = DiffForcingTransformer()
    n = sum(p.numel() for p in m.parameters())
    print("params %.3f M" % (n / 1e6))
    print("tokens/frame", TOKENS, "| window", TOKENS * FRAMES)
    x = torch.randn(2, FRAMES, 3, HEIGHT, WIDTH).clamp(-1, 1)
    act = torch.randint(0, NUM_ACTIONS, (2, FRAMES))
    loss, info = df_batch_loss(m, x, act)
    loss.backward()
    print("loss %.4f finite %s" % (loss.item(), bool(torch.isfinite(loss))))
    print("sigma sample rows:", info["sigma"].tolist())
