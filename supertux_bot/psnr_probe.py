"""Evaluate one checkpoint on the SAME validation protocol, for different dataset roots.

The 24 h run's val PSNR cannot be compared with the previous stage once the training pool changes,
because ``make_val_batch`` draws its fixed windows from that pool with a seed. This script rebuilds
the exact validation batch for a given dataset root and scores a checkpoint on it, so "did the model
get worse?" and "did the windows get harder?" become separable:

    python supertux_bot/psnr_probe.py --data data/mix_l8      --ckpt <baseline>
    python supertux_bot/psnr_probe.py --data data/mix_l9      --ckpt <baseline>
    python supertux_bot/psnr_probe.py --data data/mix_l9      --ckpt <live>

If the baseline scores lower on mix_l9 than on mix_l8, the val drop is the window mix, not the model.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from gamewm.data.native96 import Native96                 # noqa: E402
from gamewm.models import edm96                           # noqa: E402
from gamewm.train import edm96_train as T                 # noqa: E402

VAL_SIGMAS = (0.05, 0.2, 0.5, 1.0)


def score(model, val_batch, dev):
    model.eval()
    obs = val_batch["obs"].to(dev)
    targets = val_batch["targets"].to(dev)
    act = val_batch["act"].to(dev)
    b = obs.shape[0]
    n = 4
    ctx = obs.reshape(b, n * 3, obs.shape[-2], obs.shape[-1])
    psnrs = []
    with torch.no_grad():
        for j, sigma in enumerate(VAL_SIGMAS):
            with torch.random.fork_rng(devices=([dev.index or 0] if dev.type == "cuda" else [])):
                torch.manual_seed(7919 + 1 + j)
                s = torch.full((b,), float(sigma), device=dev)
                noisy = model.apply_noise(targets[:, 0], s, model.cfg.sigma_offset_noise)
                cs = model.compute_conditioners(s)
                out = model.compute_model_output(noisy, ctx, act, cs, torch.zeros(b, device=dev))
                pred = model.wrap_model_output(noisy, out, cs)
                mse = float(torch.nn.functional.mse_loss(pred, targets[:, 0]))
                psnrs.append(10.0 * math.log10(4.0 / max(mse, 1e-12)))
    return float(np.mean(psnrs)), psnrs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--split", default="train", choices=("train", "test"),
                    help="which split's windows to score (test uses no val holdout)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    dev = torch.device(args.device)

    val_ds = Native96(args.split, "train", root=str(Path(args.data).resolve()))
    rng = np.random.default_rng(7919)
    w = val_ds.sample(args.batch, rng, seq_targets=1, val=(args.split == "train"))
    batch = {"obs": torch.from_numpy(np.ascontiguousarray(w.obs)),
             "targets": torch.from_numpy(np.ascontiguousarray(w.targets)),
             "act": torch.from_numpy(np.ascontiguousarray(w.act))}

    ckpt = T.load_checkpoint(Path(args.ckpt), dev)
    model = T.FiveSlotDenoiser(edm96.make_denoiser_config()).to(dev)
    model.load_state_dict({k: v.to(dev) for k, v in (ckpt.get("ema") or ckpt["model"]).items()})
    mean, per = score(model, batch, dev)
    print("%-34s %-28s %s_psnr %.3f  (h1..h4 %s)"
          % (Path(args.data).name, Path(args.ckpt).parent.name + "/" + Path(args.ckpt).name,
             args.split, mean, " ".join("%.2f" % p for p in per)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
