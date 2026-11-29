"""Small convolutional autoencoder: 96x64 RGB -> 8x12x8 latent -> back.

Astra's #3 (pixel -> latent) needs a qualification before any DiT time is spent on it: reconstruct
held-out clips, measure PSNR against the 35 dB rendering target, and time encode/decode. This module
provides the codec and its training loop; `qualify` in the trainer script reports the numbers.

Design: 3 stride-2 stages take 3x64x96 to 8x8x12 of 8 channels (8x compression in each spatial axis),
decoder mirrors it with nearest-neighbour upsampling. Latent is normalised to roughly unit scale so the
diffusion model's sigma_data can stay 0.5.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

C_LAT = 8
DOWN = 4          # 96x64 -> 24x16; 8x compression lost sprite edges at 21 dB


def _block(cin, cout, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=stride, padding=1),
        nn.GroupNorm(8, cout),
        nn.SiLU(inplace=True),
    )


class Encoder(nn.Module):
    def __init__(self, c_lat=C_LAT):
        super().__init__()
        self.net = nn.Sequential(
            _block(3, 64), _block(64, 64, 2),        # 32x48
            _block(64, 128), _block(128, 128, 2),    # 16x24
            _block(128, 192), _block(192, 192),
            nn.Conv2d(192, c_lat, 3, padding=1),
        )

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self, c_lat=C_LAT):
        super().__init__()
        self.net = nn.Sequential(
            _block(c_lat, 192), _block(192, 192),
            nn.Upsample(scale_factor=2, mode="nearest"), _block(192, 128), _block(128, 128),  # 32x48
            nn.Upsample(scale_factor=2, mode="nearest"), _block(128, 64), _block(64, 64),     # 64x96
            nn.Conv2d(64, 3, 3, padding=1),
        )

    def forward(self, z):
        return torch.tanh(self.net(z))


class AutoEncoder(nn.Module):
    def __init__(self, c_lat=C_LAT):
        super().__init__()
        self.enc = Encoder(c_lat)
        self.dec = Decoder(c_lat)
        # fixed latent scale so the diffusion model sees O(1) inputs
        self.register_buffer("lat_mu", torch.zeros(1, c_lat, 1, 1), persistent=True)
        self.register_buffer("lat_sd", torch.ones(1, c_lat, 1, 1), persistent=True)

    def encode(self, x, normalise=True):
        z = self.enc(x)
        return (z - self.lat_mu) / self.lat_sd if normalise else z

    def decode(self, z, denormalise=True):
        return self.dec(z * self.lat_sd + self.lat_mu if denormalise else z)

    def forward(self, x):
        return self.decode(self.encode(x))


def ae_loss(recon, x, l1_weight=1.0):
    l1 = (recon - x).abs().mean()
    return l1_weight * l1, {"l1": float(l1)}


def psnr_from_mse(mse, peak=2.0):
    return 10.0 * math.log10(peak ** 2 / max(float(mse), 1e-12))
