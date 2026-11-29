"""Does the world survive pressing LEFT while sprinting RIGHT? (the case the demo complaint is about)

cf_pan_eval measures stand_left/stand_right contexts. Those are NOT what a player does: a player runs
right, then presses left. This script finds windows where the ground truth shows rightward motion and a
RIGHT command, rolls the model out holding LEFT, and reports three things per horizon:

  pan      commanded camera pan, px/frame  (negative = world moving right, i.e. consistent motion)
  d_frame  mean |delta| between consecutive generated frames, /255  (collapse detector: -> 0 = frozen)
  psnr_t0  PSNR of generated frame t against the FIRST generated frame (collapse to a still image)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from gamewm.models import edm96
from gamewm.train import edm96_train as T


def mean_pan(frames):
    import cv2
    out = []
    for i in range(len(frames) - 1):
        a = cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY).astype(np.float32)
        b = cv2.cvtColor(frames[i + 1], cv2.COLOR_RGB2GRAY).astype(np.float32)
        try:
            (dx, _), _ = cv2.phaseCorrelate(a, b)
            out.append(float(dx))
        except cv2.error:
            pass
    return float(np.mean(out)) if out else 0.0


def d_frame(frames):
    f = frames.reshape(len(frames), -1).astype(np.float32)
    return float(np.mean(np.abs(np.diff(f, axis=0)))) / 255.0


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 99.0 if mse < 1e-9 else 10.0 * np.log10(255.0 ** 2 / mse)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--limit", type=int, default=6)
    ap.add_argument("--noise-seed", type=int, default=6100)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    dev = torch.device(args.device)
    root = Path(args.data).resolve()
    ck = T.load_checkpoint(Path(args.ckpt), dev)
    model = T.FiveSlotDenoiser(edm96.make_denoiser_config()).to(dev)
    model.load_state_dict({k: v.to(dev) for k, v in (ck.get("ema") or ck["model"]).items()})
    model.eval()
    sampler = edm96.build_sampler(model, steps=3)
    print("ckpt %s step %s" % (Path(args.ckpt).name, ck.get("step")))

    rows = []
    for split in ("train", "test"):
        for f in sorted((root / "shards" / split).glob("*.npy")):
            if "_m." in f.name or len(rows) >= args.limit:
                continue
            frames = np.load(f)
            acts = np.load(root / "actions" / split / f.name)
            raw = np.concatenate([acts[:1], acts[:-1]])
            d = raw // 4
            # a real reversal: >=8 frames of RIGHT, before that some LEFT, and RIGHT now
            i = None
            for k in range(20, len(d) - args.steps - 8):
                if (d[k - 5:k + 1] == 2).all() and (d[k + 1:k + 4] == 1).any():
                    i = k
                    break
            if i is None:
                continue
            ctx = frames[i - 3:i + 1]
            obs = torch.from_numpy(ctx.astype(np.float32) / 127.5 - 1.0).permute(0, 3, 1, 2)[None].to(dev)
            hist = [int(raw[i - 4 + j]) if i - 4 + j >= 0 else 0 for j in range(4)]
            seq = []
            with torch.no_grad():
                for k in range(args.steps):
                    aids = hist[-4:] + [4]              # LEFT, held; queue rolls with the images
                    nxt = edm96.sample_next_frame(model, sampler, obs,
                                                  torch.tensor([aids], dtype=torch.long, device=dev),
                                                  noise_seed=args.noise_seed + k)
                    seq.append(edm96.to_uint8(nxt[0].float().cpu()).permute(1, 2, 0).numpy())
                    hist.append(4)
                    obs = torch.cat([obs[:, 1:], nxt[:, None]], dim=1)
            g = np.stack(seq)
            rows.append((f.stem, mean_pan(g), d_frame(g),
                         psnr(g[-1], g[0]), psnr(g[-1], g[len(g) // 2])))
            print("  %-34s pan %+.2f  d_frame %.4f  psnr(t48,t0) %.2f  psnr(t48,t24) %.2f"
                  % (f.stem[:34], rows[-1][1], rows[-1][2], rows[-1][3], rows[-1][4]))

    if not rows:
        print("no reversal windows found")
        return 1
    a = np.array([r[1:] for r in rows], dtype=float)
    print("\nREVERSAL (sprint RIGHT -> hold LEFT), n=%d, %d steps" % (len(rows), args.steps))
    print("  pan median %+.2f px/frame   d_frame median %.4f   psnr(t_end,t0) median %.2f"
          % (np.median(a[:, 0]), np.median(a[:, 1]), np.median(a[:, 2])))
    print("  frozen (<0.0005 d_frame): %d/%d" % (int((a[:, 1] < 0.0005).sum()), len(a)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
