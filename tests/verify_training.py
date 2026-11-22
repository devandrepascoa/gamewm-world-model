"""Verification suite for the world-model training code.

Fast, targeted checks of the kind that catch silent training bugs:

  flow math invariants, finite-difference velocity check, EMA closed form,
  metrics sanity, action-path sensitivity, dataset alignment invariants,
  overfit gates (x0 objective), reproducibility.

Run:  python -m tests.verify_training [--gpu]
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from gamewm.data.dataset import WindowDataset  # noqa: E402
from gamewm.eval.metrics import psnr, ssim  # noqa: E402
from gamewm.models.dit import DiT  # noqa: E402
from gamewm.train.loop import EMA, build_model  # noqa: E402

RESULTS = []


def check(name, fn):
    try:
        detail = fn()
        RESULTS.append((name, "PASS", detail or ""))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, "FAIL", f"{type(e).__name__}: {e}"))


# ------------------------------------------------------------------ flow math
def flow_reparam_inverse():
    """x_t = (1-t)x0 + t*eps must be invertible: eps = (x_t-(1-t)x0)/t."""
    torch.manual_seed(0)
    x0 = torch.randn(4, 3, 4, 8, 8, dtype=torch.float64)
    eps = torch.randn_like(x0)
    t = torch.rand(4, dtype=torch.float64).clamp(0.2, 0.99)
    tt = t.view(-1, 1, 1, 1, 1)
    x_t = (1 - tt) * x0 + tt * eps
    eps_rec = (x_t - (1 - tt) * x0) / tt
    err = (eps_rec - eps).abs().max().item()
    assert err < 1e-10, f"inverse error {err}"
    return f"max err {err:.2e}"


def flow_velocity_finite_difference():
    """The flow velocity eps-x0 equals d x_t / dt."""
    torch.manual_seed(0)
    x0 = torch.randn(2, 3, 4, 8, 8, dtype=torch.float64)
    eps = torch.randn_like(x0)
    t = 0.4
    h = 1e-5
    x_t = (1 - t) * x0 + t * eps
    x_th = (1 - (t + h)) * x0 + (t + h) * eps
    v_num = (x_th - x_t) / h
    v_true = eps - x0
    err = (v_num - v_true).abs().max().item()
    assert err < 1e-4, f"velocity mismatch {err}"
    return f"max err {err:.2e}"


# ------------------------------------------------------------------------ EMA
def ema_closed_form():
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 4)
    ema = EMA(model, decay=0.9)
    start = {k: v.clone() for k, v in model.state_dict().items()}
    for _ in range(3):
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.1)
        ema.update(model)
    d = 0.9
    expected = (d ** 3) * start["weight"]
    for k in range(1, 4):
        expected = expected + (1 - d) * (d ** (3 - k)) * (start["weight"] + 0.1 * k)
    err = (ema.shadow["weight"] - expected).abs().max().item()
    assert err < 1e-5, f"EMA mismatch {err}"
    return f"max err {err:.2e}"


# -------------------------------------------------------------------- metrics
def metrics_sanity():
    torch.manual_seed(0)
    a = torch.rand(1, 3, 8, 8)
    # identical images -> metric clamps MSE at 1e-10 -> 100 dB
    assert psnr(a, a) > 60.0, psnr(a, a)
    assert ssim(a, a) > 0.99
    # (T, C, H, W) and (B, C, T, H, W) inputs must be handled, not crash
    x = torch.rand(4, 3, 8, 8)
    y = torch.rand(2, 3, 4, 8, 8)
    assert ssim(x, x) > 0.99
    assert ssim(y, y) > 0.99
    return "psnr/ssim sane, multi-frame ok"


# ---------------------------------------------------------- action-path check
def action_path_sensitivity(gpu):
    """Zeroed vs GT actions must change the output after a short fit."""
    dev = torch.device("cuda" if gpu and torch.cuda.is_available() else "cpu")
    cfg = {"data": {"context": 8, "target": 4},
           "model": {"res": [36, 48], "dim": 128, "depth": 2, "heads": 4,
                     "patch": [4, 6, 6], "in_ch": 9, "action_embed": True}}
    m = build_model(cfg).to(dev)
    torch.manual_seed(0)
    ctx = torch.randn(2, 3, 8, 36, 48, device=dev)
    tgt = torch.randn(2, 3, 4, 36, 48, device=dev)
    act = torch.zeros(2, 4, dtype=torch.long, device=dev)
    act[0] = 2  # RIGHT
    act[1] = 1  # LEFT
    bits = torch.stack([((act >> i) & 1).float() for i in range(6)], dim=-1)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    m.train()
    for _ in range(120):
        noisy = (1 - 0.5) * tgt + 0.5 * torch.randn_like(tgt)
        cond = torch.zeros(2, 6, 12, 36, 48, device=dev)
        cond[:, :, 8:] = bits.permute(0, 2, 1)[:, :, :, None, None].expand(-1, -1, -1, 36, 48)
        out = m(torch.cat([torch.cat([ctx, noisy], dim=2), cond], dim=1),
                torch.full((2,), 0.5, device=dev), act=bits)
        loss = ((out[:, :, -4:] - tgt) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    m.eval()
    with torch.no_grad():
        noisy = (1 - 0.5) * tgt + 0.5 * torch.randn_like(tgt)
        cond = torch.zeros(2, 6, 12, 36, 48, device=dev)
        cond[:, :, 8:] = bits.permute(0, 2, 1)[:, :, :, None, None].expand(-1, -1, -1, 36, 48)
        inp = torch.cat([torch.cat([ctx, noisy], dim=2), cond], dim=1)
        t = torch.full((2,), 0.5, device=dev)
        a = m(inp, t, act=bits)[:, :, -4:]
        b = m(inp, t, act=torch.zeros_like(bits))[:, :, -4:]
    rel = (a - b).norm().item() / max(1e-8, a.norm().item())
    assert rel > 1e-3, f"actions ignored (relative output change {rel:.2e})"
    return f"relative change {rel:.3f}"


# -------------------------------------------------------- dataset invariants
def dataset_invariants(root="data/supertux_l1_48"):
    man = Path(root)
    import json
    m = json.loads((man / "manifest.json").read_text())
    lv = [l for l in m["levels"] if not l.get("skipped")]
    assert len(lv) > 900, f"too few runs {len(lv)}"
    train = [l for l in lv if l["split"] == "train"]
    f = train[0]
    name = f["name"]
    shard = np.load(man / "shards" / "train" / f"{name}.npy", mmap_mode="r")
    act = np.load(man / "actions" / "train" / f"{name}.npy")
    st = np.load(man / "states" / "train" / f"{name}.npy")
    val = np.load(man / "valid" / "train" / f"{name}.npy")
    assert len(shard) == len(act) == len(st) == len(val), "length mismatch"
    # frame-level holdout: no train-valid frame inside the test band
    xs = st[val.astype(bool), 0]
    in_band = ((xs >= 4200) & (xs < 6000)).sum()
    assert in_band == 0, f"{in_band} train-valid frames inside test band"
    # and val band excluded from train
    in_val = ((xs >= 1600) & (xs < 2400)).sum()
    assert in_val == 0, f"{in_val} train-valid frames inside val band"
    # actions are 6-bit masks
    assert act.min() >= 0 and act.max() < 64, "action masks out of range"
    return f"{len(lv)} runs, first shard {len(shard)} frames aligned"


# ------------------------------------------------------------- overfit gates
def overfit_gate_x0(gpu):
    """Train on 8 windows with the REAL corrupt() path; then verify the sampler."""
    from gamewm.diffusion.flow import corrupt, sample_chunk
    dev = torch.device("cuda" if gpu and torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    cfg = {"data": {"context": 16, "target": 4},
           "model": {"res": [36, 48], "dim": 256, "depth": 8, "heads": 4,
                     "patch": [4, 6, 6], "in_ch": 9, "action_embed": True}}
    m = build_model(cfg).to(dev)
    # realistic image range [-1, 1] (randn would be outside the sampler's clamp)
    ctx = torch.rand(8, 3, 16, 36, 48, device=dev) * 2 - 1
    tgt = ctx[:, :, -1:].expand(-1, -1, 4, -1, -1).contiguous()
    acts = torch.zeros(8, 4, dtype=torch.long, device=dev)
    bits = torch.stack([((acts >> i) & 1).float() for i in range(6)], dim=-1)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    m.train()
    for _ in range(700):
        t = torch.rand(8, device=dev)
        noisy, x0 = corrupt(tgt, t)
        cond = torch.zeros(8, 6, 20, 36, 48, device=dev)
        cond[:, :, 16:] = bits.permute(0, 2, 1)[:, :, :, None, None].expand(-1, -1, -1, 36, 48)
        out = m(torch.cat([torch.cat([ctx, noisy], dim=2), cond], dim=1), t, act=bits)[:, :, -4:]
        loss = ((out - x0) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    assert loss.item() < 0.03, f"training loss gate failed: {loss.item():.4f}"
    m.eval()
    with torch.no_grad():
        p8 = sample_chunk(m, ctx, steps=8, actions=acts)
        p2 = sample_chunk(m, ctx, steps=2, actions=acts)
        mse8 = ((p8 - tgt) ** 2).mean().item()
        mse2 = ((p2 - tgt) ** 2).mean().item()
    assert mse8 < 0.05, f"sampler gate failed: mse {mse8:.4f}"
    assert mse2 < 0.05, f"2-step sampler gate failed: mse {mse2:.4f}"
    return f"train {loss.item():.4f} sampled mse8 {mse8:.4f} mse2 {mse2:.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true")
    args = ap.parse_args()
    check("flow.reparam_inverse", flow_reparam_inverse)
    check("flow.velocity_finite_difference", flow_velocity_finite_difference)
    check("ema.closed_form", ema_closed_form)
    check("metrics.sanity", metrics_sanity)
    check("data.invariants", dataset_invariants)
    check("overfit.x0_gate", lambda: overfit_gate_x0(args.gpu))
    check("action.path_sensitivity", lambda: action_path_sensitivity(args.gpu))
    width = max(len(n) for n, _, _ in RESULTS)
    for name, status, detail in RESULTS:
        print(f"{name:<{width}}  {status:4s}  {detail}")
    fails = [r for r in RESULTS if r[1] == "FAIL"]
    print(f"\n{len(RESULTS) - len(fails)}/{len(RESULTS)} passed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
