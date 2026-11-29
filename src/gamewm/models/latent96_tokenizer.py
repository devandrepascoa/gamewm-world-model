"""Frame-local convolutional tokenizer for native 96×64 RGB."""
import torch
from torch import nn


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
        )

    def forward(self, x):
        return x + self.body(x)


class Tokenizer96(nn.Module):
    channels = 8
    height = 32
    width = 48

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.PixelUnshuffle(2), nn.Conv2d(12, 48, 3, padding=1),
            Residual(48), Residual(48), nn.Conv2d(48, self.channels, 3, padding=1),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(self.channels, 48, 3, padding=1), Residual(48), Residual(48),
            nn.Conv2d(48, 12, 3, padding=1), nn.PixelShuffle(2),
        )
        self.register_buffer("center", torch.zeros(1, self.channels, 1, 1))
        self.register_buffer("scale", torch.ones(1, self.channels, 1, 1))

    def forward(self, rgb):
        return self.decoder(self.encoder(rgb))

    def encode(self, rgb):
        return (self.encoder(rgb).float() - self.center) * self.scale

    def decode(self, latent):
        return self.decoder(latent / self.scale + self.center).float().clamp(-1, 1)

    def encode_video(self, rgb):
        return self.encode(rgb.flatten(0, 1)).unflatten(0, rgb.shape[:2])


def to_uint8(rgb):
    return ((rgb.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


def from_uint8(rgb):
    return rgb.float().div(127.5).sub(1)
