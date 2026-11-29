"""Convolutional absolute-frame VAE for goal v9."""
import torch
from torch import nn
from torch.nn import functional as F

from gamewm.models.residual96_codec import rgb8, rgb_float

KIND = "vae96_codec"
CHANNELS, HEIGHT, WIDTH = 8, 16, 24
SHAPE = (CHANNELS, HEIGHT, WIDTH)
KL_WEIGHT = 1e-5
EDGE_WEIGHT = 0.05
LATENT_STD = 0.5
LATENT_STD_FLOOR = 0.05
PIXEL_SIGMAS = (0.05, 0.2, 0.5, 1.0)


class ConvResidual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
        )

    def forward(self, x):
        return x + self.net(x)


class VAE96(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.PixelUnshuffle(2),
            nn.Conv2d(12, 48, 3, padding=1), nn.SiLU(),
            nn.Conv2d(48, 96, 3, stride=2, padding=1), nn.SiLU(),
            ConvResidual(96), ConvResidual(96),
            nn.Conv2d(96, 2 * CHANNELS, 1),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(CHANNELS, 96, 3, padding=1), nn.SiLU(),
            ConvResidual(96), ConvResidual(96),
            nn.Conv2d(96, 4 * 48, 3, padding=1), nn.PixelShuffle(2), nn.SiLU(),
            ConvResidual(48),
            nn.Conv2d(48, 12, 3, padding=1), nn.PixelShuffle(2),
        )
        self.register_buffer("center", torch.zeros(1, CHANNELS, 1, 1))
        self.register_buffer("scale", torch.ones(1, CHANNELS, 1, 1))
        self.register_buffer("pixel_noise_sigmas", torch.zeros(len(PIXEL_SIGMAS)))

    def posterior(self, pixels):
        mean, logvar = self.encoder(pixels.contiguous(memory_format=torch.channels_last)).float().chunk(2, 1)
        return mean, logvar.clamp(-16, 4)

    def encode_pixels(self, pixels):
        """Encode float RGB, including unclipped corruptions in the matched denoise probe."""
        mean, _ = self.posterior(pixels)
        return (mean - self.center) / self.scale

    def encode(self, frames):
        return self.encode_pixels(rgb_float(frames))

    def decode_pixels(self, raw):
        return self.decoder(raw.contiguous(memory_format=torch.channels_last)).float()

    def decode(self, latents, *, check_finite=False):
        pixels = self.decode_pixels(latents.float() * self.scale + self.center)
        if check_finite and not (torch.isfinite(latents).all() & torch.isfinite(pixels).all()).item():
            raise ValueError("Non-finite VAE evaluation output before RGB8 quantization")
        return rgb8(pixels)

    def objective(self, pixels):
        mean, logvar = self.posterior(pixels)
        raw = mean + (0.5 * logvar).exp() * torch.randn_like(mean)
        decoded = self.decode_pixels(raw)
        mse = F.mse_loss(decoded, pixels)
        edge = (F.l1_loss(decoded.diff(dim=-1), pixels.diff(dim=-1)) +
                F.l1_loss(decoded.diff(dim=-2), pixels.diff(dim=-2))) / 2
        kl = 0.5 * (mean.square() + logvar.exp() - 1 - logvar).mean()
        return mse + EDGE_WEIGHT * edge + KL_WEIGHT * kl, (mse, edge, kl)
