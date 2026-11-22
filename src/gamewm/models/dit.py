"""Pixel-space 3D DiT for action-free next-chunk video prediction.

The model sees a fixed window of ``context + target`` frames, tokenized with an
non-overlapping 3D conv patch embedding. Context frames are clean, the target
frames carry the diffusion noise. A learned 3D position embedding indexes the
fixed ``(chunks, h, w)`` token grid, so no RoPE is needed at this stage.

Shapes:
    x    : (B, 3, T=C+target, H, W) in [-1, 1]
    t    : (B,) in [0, 1], 0 = clean, 1 = noise
    out  : (B, 3, T, H, W) predicted velocity (only the last `target` frames
           are used by the loss / sampler)
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class TimestepEmbedder(nn.Module):
    def __init__(self, dim, freq_dim=256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim)
        )

    def forward(self, t):
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device) / half
        )
        args = t[:, None] * freqs[None] * 1000.0
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb)


class DiTBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)
        )
        # AdaLN-zero: start as identity, gates at zero.
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x, c):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(c).chunk(6, dim=-1)
        b, n, d = x.shape

        h = self.norm1(x) * (1 + scale1[:, None]) + shift1[:, None]
        q, k, v = (
            self.qkv(h)
            .reshape(b, n, 3, self.heads, d // self.heads)
            .permute(2, 0, 3, 1, 4)
        )
        h = F.scaled_dot_product_attention(q, k, v)
        h = h.transpose(1, 2).reshape(b, n, d)
        x = x + gate1[:, None] * self.proj(h)

        h = self.norm2(x) * (1 + scale2[:, None]) + shift2[:, None]
        x = x + gate2[:, None] * self.mlp(h)
        return x


class DiT(nn.Module):
    def __init__(
        self,
        res=32,
        context=8,
        target=4,
        patch=(4, 4, 4),
        dim=384,
        depth=12,
        heads=6,
        channels=3,
        mlp_ratio=4.0,
        in_ch=None,
        action_embed=False,
        post_conv=False,
    ):
        super().__init__()
        if isinstance(res, (list, tuple)):
            self.res_h, self.res_w = int(res[0]), int(res[1])
        else:
            self.res_h = self.res_w = int(res)
        self.res = (self.res_h, self.res_w)
        self.context = context
        self.target = target
        self.channels = channels
        self.in_ch = channels if in_ch is None else int(in_ch)
        self.pt, self.p_h, self.p_w = patch
        total_frames = context + target
        assert total_frames % self.pt == 0, "temporal patch must divide the window"
        assert self.res_h % self.p_h == 0 and self.res_w % self.p_w == 0
        self.grid = (
            total_frames // self.pt,
            self.res_h // self.p_h,
            self.res_w // self.p_w,
        )
        n_tokens = self.grid[0] * self.grid[1] * self.grid[2]

        self.proj = nn.Conv3d(
            self.in_ch, dim, kernel_size=patch, stride=patch
        )
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, dim))
        nn.init.normal_(self.pos, std=0.02)
        self.t_emb = TimestepEmbedder(dim)
        self.action_embed = bool(action_embed)
        self.act_mlp = None
        if self.action_embed:
            self.act_mlp = nn.Sequential(
                nn.Linear(6 * target, dim), nn.SiLU(), nn.Linear(dim, dim)
            )
            nn.init.zeros_(self.act_mlp[-1].weight)
            nn.init.zeros_(self.act_mlp[-1].bias)
        self.blocks = nn.ModuleList(
            [DiTBlock(dim, heads, mlp_ratio) for _ in range(depth)]
        )
        self.norm_out = nn.LayerNorm(dim, elementwise_affine=False)
        self.ada_out = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        nn.init.zeros_(self.ada_out[-1].weight)
        nn.init.zeros_(self.ada_out[-1].bias)
        out_ch = channels * self.pt * self.p_h * self.p_w
        self.head = nn.Linear(dim, out_ch)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        # optional learned 3x3 residual conv after patch assembly (seam fix)
        self.post_conv = bool(post_conv)
        self.post = None
        if self.post_conv:
            self.post = nn.Conv2d(channels, channels, 3, padding=1)
            nn.init.zeros_(self.post.weight)
            nn.init.zeros_(self.post.bias)

    def forward(self, x, t, grad_ckpt=False, act=None):
        b = x.shape[0]
        x = self.proj(x)  # (B, dim, gt, gh, gw)
        x = x.flatten(2).transpose(1, 2)  # (B, N, dim)
        x = x + self.pos
        c = self.t_emb(t)
        if self.action_embed and act is not None:
            # act: (B, target, 6) binary action bits for the generated frames
            c = c + self.act_mlp(act.float().flatten(1))

        for blk in self.blocks:
            if grad_ckpt and self.training:
                x = checkpoint(blk, x, c, use_reentrant=False)
            else:
                x = blk(x, c)

        shift, scale = self.ada_out(c).chunk(2, dim=-1)
        x = self.norm_out(x) * (1 + scale[:, None]) + shift[:, None]
        x = self.head(x)

        gt, gh, gw = self.grid
        x = x.view(b, gt, gh, gw, self.channels, self.pt, self.p_h, self.p_w)
        x = x.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
        out = x.view(
            b, self.channels, gt * self.pt, gh * self.p_h, gw * self.p_w
        )
        if self.post_conv:
            bb, cc, nn_, hh, ww = out.shape
            y = out.permute(0, 2, 1, 3, 4).reshape(bb * nn_, cc, hh, ww)
            y = self.post(y).view(bb, nn_, cc, hh, ww).permute(0, 2, 1, 3, 4)
            out = out + y
        return out
