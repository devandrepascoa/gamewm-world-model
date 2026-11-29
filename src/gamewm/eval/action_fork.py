"""Instrumentation #1 from goal v6: does the outgoing command actually move the output?

Every N updates, take one window, run the denoiser twice with identical inputs and noise and every
action slot identical except ID 5 (RIGHT vs LEFT), and report the RMS difference plus the signed
panel displacement of the predicted frame. If the two branches are indistinguishable the command is
not reaching the output, whatever the loss curve says.

Logged to action.csv: step, rms_delta, dx_right, dx_left, dx_gap.
"""
from __future__ import annotations

import numpy as np
import torch


def _mean_pan_single(a, b):
    """Signed horizontal shift between two 2-D grayscale frames (px)."""
    import cv2
    ga = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float32)
    try:
        (dx, _dy), _r = cv2.phaseCorrelate(ga, gb)
        return float(dx)
    except cv2.error:
        return 0.0


@torch.no_grad()
def action_fork(model, x, act, sigma_min, dev, right=9, left=4):
    """x (B,5,3,H,W) in [-1,1]; act (B,5). Returns dict of diagnostics."""
    act_r = act.clone(); act_r[:, -1] = right
    act_l = act.clone(); act_l[:, -1] = left
    sig = torch.full((x.shape[0], 5), float(sigma_min), device=dev)
    sig[:, -1] = 0.3                       # a moderate, well-trained noise level
    g = torch.Generator(device=dev); g.manual_seed(7)
    xn = x[:, -1] + torch.randn_like(x[:, -1]) * 0.3
    full = torch.cat([x[:, :4], xn.unsqueeze(1)], dim=1)
    dr = model.denoise(full, sig, act_r)[:, -1]
    dl = model.denoise(full, sig, act_l)[:, -1]
    rms = float((dr - dl).pow(2).mean().sqrt())
    u8r = ((dr[0].clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    u8l = ((dl[0].clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    u8c = ((x[0, -1].clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    dx_r = _mean_pan_single(u8c, u8r)
    dx_l = _mean_pan_single(u8c, u8l)
    return {"rms_delta": rms, "dx_right": dx_r, "dx_left": dx_l, "dx_gap": dx_r - dx_l}
