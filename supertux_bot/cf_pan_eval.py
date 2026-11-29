"""Does the model MOVE when it rolls out? Compare generated camera pan against ground truth.

The landmark tracker the trainer logs was meant to answer this but is noisy and reports 0.0 when its
lock fails, so it cannot be trusted. `mean_pan` (phase correlation on consecutive frames) is the
instrument that was validated against real play, where it reads ~1.5 px/frame rightward and ~0.8
leftward. This script rolls out the commanded and opposite actions from held-out contexts and compares
the generated pan with the ground-truth pan for the same segment.

A model that produces convincing but frozen futures shows near-zero pan while GT pans; a model that
moves too fast shows the reverse.

    python supertux_bot/cf_pan_eval.py --data data/holdout_cov --ckpt <ckpt> --steps 32
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from gamewm.models import edm96                          # noqa: E402
from gamewm.train import edm96_train as T                # noqa: E402

KEY = {"stand_left": 5, "stand_right": 9}
DIR_OF = {5: 1, 4: 1, 9: 2, 8: 2}


def mean_pan(frames, stride=2):
    import cv2
    out = []
    for i in range(0, len(frames) - 1, max(1, stride)):
        a = cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY).astype(np.float32)
        b = cv2.cvtColor(frames[i + 1], cv2.COLOR_RGB2GRAY).astype(np.float32)
        try:
            (dx, _dy), _r = cv2.phaseCorrelate(a, b)
        except cv2.error:
            continue
        out.append(float(dx))
    return float(np.mean(out)) if out else 0.0


def key_start(acts, key_id):
    want = DIR_OF[int(key_id)]
    on = (acts.astype(int) >> 2) == want
    run = 0
    for i, v in enumerate(on):
        run = run + 1 if v else 0
        if run >= 4:
            return i - 3
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--noise-seed", type=int, default=6100,
                    help="base sampler noise seed; vary it to check the result is not one draw")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    dev = torch.device(args.device)
    root = Path(args.data).resolve()
    ckpt = T.load_checkpoint(Path(args.ckpt), dev)
    model = T.FiveSlotDenoiser(edm96.make_denoiser_config()).to(dev)
    model.load_state_dict({k: v.to(dev) for k, v in (ckpt.get("ema") or ckpt["model"]).items()})
    model.eval()
    sampler = edm96.build_sampler(model, steps=3)
    print("ckpt step %s | data %s" % (ckpt.get("step"), root.name))

    rows = []
    for split in ("train", "test"):
        for f in sorted((root / "shards" / split).glob("*.npy")):
            bev = next((b for b in KEY if f.stem.endswith("_" + b)), None)
            if bev is None or sum(1 for r in rows if r[0] == bev) >= args.limit:
                continue
            frames = np.load(f)
            acts = np.load(root / "actions" / split / f.name)
            raw = np.concatenate([acts[:1], acts[:-1]])
            ks = key_start(raw, KEY[bev])
            if ks is None or ks < 5 or ks + 4 + args.steps >= len(frames):
                continue
            ctx = frames[ks - 3:ks + 1]
            gt = frames[ks + 1:ks + 1 + args.steps]
            out = {}
            for label, aid in (("cmd", KEY[bev]), ("opp", 9 if DIR_OF[KEY[bev]] == 1 else 5)):
                obs = torch.from_numpy(ctx.astype(np.float32) / 127.5 - 1.0)
                obs = obs.permute(0, 3, 1, 2)[None].to(dev)
                hist = [int(acts[ks - 4 + j]) if ks - 4 + j >= 0 else 0 for j in range(4)]
                seq = []
                with torch.no_grad():
                    for k in range(args.steps):
                        aids = hist[-4:] + [aid]
                        slots = torch.tensor([aids], dtype=torch.long, device=dev)
                        nxt = edm96.sample_next_frame(model, sampler, obs, slots, noise_seed=args.noise_seed + k)
                        seq.append(edm96.to_uint8(nxt[0].float().cpu()).permute(1, 2, 0).numpy())
                        hist.append(aid)
                        obs = torch.cat([obs[:, 1:], nxt[:, None]], dim=1)
                out[label] = mean_pan(np.stack(seq))
            out["gt"] = mean_pan(gt)
            rows.append((bev, f.stem, out))
            print("  %-30s %-12s gt %+.2f  cmd %+.2f  opp %+.2f px/frame"
                  % (f.stem[:30], bev, out["gt"], out["cmd"], out["opp"]))

    if not rows:
        print("no stand_start runs found")
        return 1
    print()
    for bev in ("stand_left", "stand_right"):
        sel = [r[2] for r in rows if r[0] == bev]
        if not sel:
            continue
        print("%-12s n=%d  gt %+.2f  cmd %+.2f  opp %+.2f px/frame"
              % (bev, len(sel),
                 float(np.mean([s["gt"] for s in sel])),
                 float(np.mean([s["cmd"] for s in sel])),
                 float(np.mean([s["opp"] for s in sel]))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
