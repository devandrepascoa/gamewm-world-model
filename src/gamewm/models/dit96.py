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


class SpatialBlock(nn.Module):
    """S: attention over the 96 patches of a single frame. No cross-frame mixing."""

    def __init__(self, dim=DIM, heads=HEADS, mlp=MLP):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, mlp)

    def forward(self, x):                    # (B*F, T, D)
        h = self.norm1(x)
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

    def forward(self, x):                    # (B*T, F, D)
        h = self.norm1(x)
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
        for blk in self.blocks:
            if isinstance(blk, SpatialBlock):
                tok = blk(tok.reshape(B * F_, n, self.dim)).reshape(B, F_, n, self.dim)
            else:
                tok = blk(tok.permute(0, 2, 1, 3).reshape(B * n, F_, self.dim))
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


def df_batch_loss(model, x, act, generator=None):
    """Diffusion-forcing loss. x (B,F,3,H,W) in [-1,1]; act (B,F).

    Half the batch: five independent sigmas, EDM loss averaged over all five frames.
    Other half: target frame gets a log-normal sigma; each context frame is clean w.p. 0.5, else
    U[0, 0.06]. Only the fifth frame is supervised there, matching how the model is deployed.
    """
    B, F_ = x.shape[0], x.shape[1]
    dev = x.device
    full = torch.rand(B, device=dev, generator=generator) < 0.5
    sigma = torch.zeros(B, F_, device=dev)
    nA = int(full.sum())
    if nA:
        sigma[full] = torch.exp(torch.randn(nA, F_, device=dev, generator=generator) * 1.2 - 0.4).clamp(SIGMA_MIN, SIGMA_MAX)
    nB = B - nA
    if nB:
        tgt = torch.exp(torch.randn(nB, device=dev, generator=generator) * 1.2 - 0.4).clamp(SIGMA_MIN, SIGMA_MAX)
        ctx_sigma = torch.rand(nB, F_ - 1, device=dev, generator=generator)
        ctx_sigma = torch.where(ctx_sigma < 0.5, torch.zeros_like(ctx_sigma),
                                torch.rand(nB, F_ - 1, device=dev, generator=generator) * 0.06)
        sigma[~full, -1] = tgt
        sigma[~full, :-1] = ctx_sigma
    noise = torch.randn_like(x)
    noisy = (x + noise * sigma.reshape(B, F_, 1, 1, 1)).float()   # fp32: EDM weights are large
    pred = model.denoise(noisy, sigma, act).float()
    x = x.float()
    # Clean context frames carry sigma exactly 0, where the EDM weight is infinite. Clamp it and, more
    # importantly, only supervised frames enter the loss: branch A supervises all five, branch B only
    # the target. Multiplying an unused frame by inf would poison the backward pass through torch.where.
    w = (sigma ** 2 + SIGMA_DATA ** 2) / (sigma.clamp_min(SIGMA_MIN) * SIGMA_DATA) ** 2
    err = ((pred - x) ** 2).mean(dim=(2, 3, 4))                                # (B,F)
    sup = torch.zeros_like(full).unsqueeze(1).expand(B, F_).clone()
    sup[:, -1] = True                       # the target frame is always supervised
    sup[full] = True                        # branch A supervises every frame
    per_ex = (w * err * sup).sum(dim=1) / sup.sum(dim=1).clamp_min(1).float()
    return per_ex.mean(), {"sigma": sigma.detach(), "full_frac": float(full.float().mean())}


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
