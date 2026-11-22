"""Evaluation metrics on ``(B, C, H, W)`` tensors in ``[-1, 1]``."""

import torch
import torch.nn.functional as F

try:  # optional: needs torchvision
    import lpips as _lpips

    _LPIPS_NET = None

    def lpips(a, b):
        global _LPIPS_NET
        if _LPIPS_NET is None:
            _LPIPS_NET = _lpips.LPIPS(net="alex", verbose=False).to(a.device).eval()
        with torch.no_grad():
            return _LPIPS_NET(a, b).mean().item()

except ImportError:  # pragma: no cover - fallback when torchvision is absent

    def lpips(a, b):
        return float("nan")


def _as_frames(x):
    """Accept (B,C,H,W), (T,C,H,W), or (B,C,T,H,W) and return (N,C,H,W)."""
    if x.dim() == 5:
        b, c, t, h, w = x.shape
        return x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    if x.dim() == 4 and x.shape[1] not in (1, 3) and x.shape[0] in (1, 3):
        return x.permute(1, 0, 2, 3).contiguous()
    return x


def psnr(a, b):
    a, b = _as_frames(a), _as_frames(b)
    a = (a + 1) / 2
    b = (b + 1) / 2
    mse = ((a - b) ** 2).mean(dim=(1, 2, 3))
    return (10.0 * torch.log10(1.0 / mse.clamp_min(1e-10))).mean().item()


def _gaussian_kernel(size=11, sigma=1.5, device=None, dtype=None):
    coords = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    return torch.outer(g, g).expand(3, 1, size, size).contiguous()


def ssim(a, b):
    a, b = _as_frames(a), _as_frames(b)
    a = (a + 1) / 2
    b = (b + 1) / 2
    k = _gaussian_kernel(device=a.device, dtype=a.dtype)
    c1, c2 = 0.01**2, 0.03**2
    mu_a = F.conv2d(a, k, padding=5, groups=3)
    mu_b = F.conv2d(b, k, padding=5, groups=3)
    sa = F.conv2d(a * a, k, padding=5, groups=3) - mu_a**2
    sb = F.conv2d(b * b, k, padding=5, groups=3) - mu_b**2
    sab = F.conv2d(a * b, k, padding=5, groups=3) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / (
        (mu_a**2 + mu_b**2 + c1) * (sa + sb + c2)
    )
    return s.mean().item()
