"""Pixel-space EDM U-Net world model (DIAMOND-style) for SuperTux 96x64.

Inputs: 4 history RGB frames [-1,1] + a noisy target frame; conditioning = EDM sigma
(Fourier embedding) + discrete action ID embedding (history actions + target action).
Output: preconditioned x0 prediction for the target frame.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class GroupNorm32(nn.GroupNorm):
    def forward(self, x):
        return super().forward(x.float()).type(x.dtype)


def norm(ch):
    return GroupNorm32(min(8, ch), ch)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, cdim, dropout=0.0):
        super().__init__()
        self.norm1 = norm(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.emb = nn.Sequential(nn.SiLU(), nn.Linear(cdim, 2 * cout))
        self.norm2 = norm(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        self.dropout = dropout

    def forward(self, x, c):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb(c)[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        h = F.silu(h)
        if self.dropout:
            h = F.dropout(h, self.dropout, self.training)
        h = self.conv2(h)
        return h + self.skip(x)


class AttnBlock(nn.Module):
    def __init__(self, ch, heads=4):
        super().__init__()
        self.norm = norm(ch)
        self.qkv = nn.Conv2d(ch, 3 * ch, 1)
        self.proj = nn.Conv2d(ch, ch, 1)
        self.heads = heads

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=1)
        q = q.reshape(b, self.heads, c // self.heads, h * w)
        k = k.reshape(b, self.heads, c // self.heads, h * w)
        v = v.reshape(b, self.heads, c // self.heads, h * w)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.reshape(b, c, h, w)
        return x + self.proj(out)


class Down(nn.Module):
    def __init__(self, cin, cout, depth, cdim):
        super().__init__()
        self.blocks = nn.ModuleList([ResBlock(cin if i == 0 else cout, cout, cdim)
                                     for i in range(depth)])
        self.pool = nn.AvgPool2d(2)

    def forward(self, x, c):
        for b in self.blocks:
            x = b(x, c)
        return x, self.pool(x)


class Up(nn.Module):
    def __init__(self, cin, cout, depth, cdim):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.proj = nn.Conv2d(cin, cout, 3, padding=1)
        self.blocks = nn.ModuleList([ResBlock(cout if i > 0 else cout, cout, cdim)
                                     for i in range(depth)])

    def forward(self, x, skip, c):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        x = self.proj(x)
        for b in self.blocks:
            x = b(x, c)
        return x


class EDMUNet(nn.Module):
    def __init__(self, resolution=(64, 96), context=4, actions=64,
                 channels=(32, 64, 96, 128), depths=(1, 1, 2, 2),
                 cdim=192, sigma_data=0.5):
        super().__init__()
        self.sigma_data = sigma_data
        self.context = context
        self.temb_dim = cdim
        in_ch = 3 * context + 3
        self.act_emb = nn.Embedding(actions, cdim)
        self.n_act = context + 1
        self.sigma_mlp = nn.Sequential(nn.Linear(cdim, cdim), nn.SiLU(), nn.Linear(cdim, cdim))
        self.in_conv = nn.Conv2d(in_ch, channels[0], 3, padding=1)
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        cin = channels[0]
        skips = [channels[0]]
        for i in range(1, len(channels)):
            self.downs.append(Down(cin, channels[i], depths[i], cdim))
            skips.append(channels[i])
            cin = channels[i]
        self.mid1 = ResBlock(cin, cin, cdim)
        self.attn = AttnBlock(cin)
        self.mid2 = ResBlock(cin, cin, cdim)
        for i in range(len(channels) - 1, 0, -1):
            cout = channels[i - 1]
            self.ups.append(Up(channels[i] + skips[i - 1], cout, depths[i], cdim))
        self.out_norm = norm(channels[0])
        self.out_conv = nn.Conv2d(channels[0], 3, 3, padding=1)
        self.register_buffer("action_pad", torch.zeros(1))

    def cond(self, sigma, act_ids):
        temb = timestep_embedding(sigma.reshape(-1), self.temb_dim)
        c = self.sigma_mlp(temb)
        b = sigma.shape[0]
        a = self.act_emb(act_ids.reshape(b, -1))  # (B, n_act, dim)
        if a.shape[1] < self.n_act:
            pad = a.new_zeros(b, self.n_act - a.shape[1], a.shape[-1])
            a = torch.cat([a, pad], dim=1)
        c = c + a.mean(dim=1)
        return c

    def forward(self, x, sigma, act_ids):
        c = self.cond(sigma, act_ids)
        h = self.in_conv(x)
        skips = [h]
        for i, d in enumerate(self.downs):
            h, hd = d(h, c)
            if i < len(self.downs) - 1:
                skips.append(hd)
            h = hd
        h = self.mid1(h, c)
        h = self.attn(h)
        h = self.mid2(h, c)
        for up in self.ups:
            h = up(h, skips.pop(), c)
        h = self.out_conv(F.silu(self.out_norm(h)))
        return h
