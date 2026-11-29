"""Standing-start action test with ground truth.

The user's observation: pressing LEFT collapses in 2-3 s, pressing RIGHT survives 10-20 s. That was
an eyeball judgement with no continuation to compare against. The world-coverage set now contains
runs that stand still and then move, so there IS ground truth for exactly that regime.

For each stand_start run (behaviour stand_left / stand_right) in a coverage dataset:
  * take the 4 frames immediately before the scripted key press,
  * roll forward under the commanded action and under the opposite one,
  * score both against the real continuation at 0.5 s, 1 s, 2 s and 3 s.

A model that understands the command keeps the correct branch ahead; a collapsing left branch shows
PSNR falling away within the first second or two.

    python supertux_bot/cf_stand_eval.py --data data/supertux_l1_96_cov_v1 \
        --ckpt data/ckpt/edm96_world/last.pt --steps 48
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from gamewm.models import edm96                        # noqa: E402
from gamewm.train import edm96_train as T              # noqa: E402

KEY = {"stand_left": 5, "stand_right": 9}              # 12-id: LEFT+ACT=5, RIGHT+ACT=9
DIR_OF = {5: 1, 4: 1, 9: 2, 8: 2}                      # direction bits (>>2), ACT ignored
#: sprint-then-reverse behaviours: the change point is a LEFT press while already moving RIGHT,
#: which is the interactive case the user reported (right survives, left collapses).
REVERSE = {"reverse": 5, "oscillate": 5, "osc_jump": 5}
HORIZONS = ((8, "0.5s"), (16, "1.0s"), (32, "2.0s"), (48, "3.0s"))


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 10.0 * np.log10(255.0 ** 2 / max(mse, 1e-6))


def reversal_start(acts: np.ndarray, right_id: int = 8, left_id: int = 4,
                   states: np.ndarray | None = None, min_speed: float = 150.0):
    """First index where a RIGHT run at SPEED is followed by a sustained LEFT run.

    The speed requirement matters: in some recorded runs the first RIGHT phase never accelerates
    (the spawn is blocked), so the mask changes at a standstill and the case is not a sprint
    reversal at all. Without this check the "reverse" numbers silently measured stand-starts.
    """
    for i in range(4, len(acts) - 6):
        dl = acts.astype(int) >> 2
        if dl[i] == DIR_OF[left_id] and dl[i - 1] == DIR_OF[right_id]:
            if np.all(dl[i:i + 4] == DIR_OF[left_id]) and np.all(dl[i - 4:i] == DIR_OF[right_id]):
                if states is not None:
                    vx = states[:, 2]
                    if abs(float(vx[i - 1])) < min_speed:
                        continue
                    if float(vx[i - 1]) < 0:      # must be moving RIGHT before the flip
                        continue
                return i
    return None


def key_start(acts: np.ndarray, key_id: int):
    """First frame of a sustained run of the key DIRECTION (the ACT bit is ignored).

    The coverage behaviours hold the action key, so a leftward press is id 5 (LEFT+ACT), not 4.
    """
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
    ap.add_argument("--data", required=True, help="coverage dataset root (with actions+states)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--limit", type=int, default=8, help="max runs per behaviour")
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
            name = f.stem
            base = name[:-3] if name.endswith("_s2") else name   # cov_v2 runs carry an _s2 suffix
            bev = next((b for b in KEY if base.endswith("_" + b)), None)
            mode = "stand"
            if bev is None:
                bev = next((b for b in REVERSE if base.endswith("_" + b)), None)
                mode = "reverse"
            if bev is None:
                continue
            if sum(1 for r in rows if r[0] == bev and r[3] == mode) >= args.limit:
                continue
            frames = np.load(f)
            acts = np.load(root / "actions" / split / f.name)
            st = np.load(root / "states" / split / f.name)
            # stored acts[i] = mask[i+1]; recover mask[i] = acts[i-1]
            raw = np.concatenate([acts[:1], acts[:-1]])
            ks = (reversal_start(raw, states=st) if mode == "reverse"
                  else key_start(raw, KEY[bev]))
            key_id = REVERSE[bev] if mode == "reverse" else KEY[bev]
            if ks is None or ks < 5 or ks + 4 + args.steps >= len(frames):
                continue
            ctx = frames[ks - 3:ks + 1]
            gt = frames[ks + 1:ks + 1 + args.steps]
            out = {}
            for label, aid in (("cmd", key_id), ("opp", 9 if DIR_OF[key_id] == 1 else 5)):
                obs = torch.from_numpy(ctx.astype(np.float32) / 127.5 - 1.0)
                obs = obs.permute(0, 3, 1, 2)[None].to(dev)
                hist = [int(acts[ks - 4 + j]) if ks - 4 + j >= 0 else 0 for j in range(4)]
                seq = []
                with torch.no_grad():
                    for k in range(args.steps):
                        aids = hist[-4:] + [aid]
                        slots = torch.tensor([aids], dtype=torch.long, device=dev)
                        nxt = edm96.sample_next_frame(model, sampler, obs, slots, noise_seed=5300 + k)
                        seq.append(edm96.to_uint8(nxt[0].float().cpu()).permute(1, 2, 0).numpy())
                        hist.append(aid)
                        obs = torch.cat([obs[:, 1:], nxt[:, None]], dim=1)
                seq = np.stack(seq)
                out[label] = {tag: psnr(seq[:h], gt[:h]) for h, tag in HORIZONS
                              if h <= len(gt) and h <= len(seq)}
            rows.append((bev, name, out, mode))
            print("  %-26s %-12s cmd %s" % (name[:26], bev,
                                           " ".join("%s=%.2f" % (k, v) for k, v in out["cmd"].items())))

    if not rows:
        print("no stand_starts found")
        return 1
    for bev in ("stand_left", "stand_right", "reverse", "oscillate", "osc_jump"):
        sel = [r[2] for r in rows if r[0] == bev]
        if not sel:
            continue
        for label in ("cmd", "opp"):
            line = []
            for _h, tag in HORIZONS:
                vals = [s[label][tag] for s in sel if tag in s[label]]
                if vals:
                    line.append("%s=%.2f" % (tag, float(np.mean(vals))))
            print("%-12s %-3s n=%d  %s" % (bev, label, len(sel), "  ".join(line)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
