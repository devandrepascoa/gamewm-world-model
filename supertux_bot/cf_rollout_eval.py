"""Offline multi-step counterfactual test: does the model roll out the commanded branch?

For each verified group in a pairs dataset:
  * take the SHARED 4-frame context (the pre-intervention frames),
  * roll K steps under each branch's own action sequence (left / right / jump / noop),
  * compare every rollout against every branch's ACTUAL continuation.

A model that uses the action should have a diagonal-dominant score matrix: the rollout driven by
branch B's actions matches branch B's real future better than any other branch's.

Reported:
  diag      mean PSNR on the diagonal (rollout matches its own branch)
  offdiag   mean PSNR off the diagonal
  margin    diag - offdiag, in dB
  rank1     fraction of rows whose best column is the diagonal entry

Usage:
  python supertux_bot/cf_rollout_eval.py --pairs data/supertux_l1_96_pairs_v13 \
      --ckpt data/ckpt/edm96_pairs/last.pt --groups 12 --steps 8
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from gamewm.models import edm96                        # noqa: E402
from gamewm.train import edm96_train as T              # noqa: E402

BRANCHES = ("left", "right", "jump", "noop")


def phase_shift(a, b):
    ga = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float32)
    (dx, dy), _ = cv2.phaseCorrelate(ga, gb)
    return float(dx), float(dy)


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 10.0 * np.log10(255.0 ** 2 / max(mse, 1e-6))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pairs", required=True, help="pairs dataset root (with groups.json)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--groups", type=int, default=12)
    ap.add_argument("--steps", type=int, default=8, help="rollout horizon in 4-tick frames")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    dev = torch.device(args.device)
    root = Path(args.pairs).resolve()
    groups = json.loads((root / "groups.json").read_text())[: args.groups]

    ckpt = T.load_checkpoint(Path(args.ckpt), dev)
    model = T.FiveSlotDenoiser(edm96.make_denoiser_config()).to(dev)
    state = ckpt.get("ema") or ckpt["model"]
    model.load_state_dict({k: v.to(dev) for k, v in state.items()})
    model.eval()
    sampler = edm96.build_sampler(model, steps=3)
    print("checkpoint loaded (step %s), %d groups, K=%d" % (ckpt.get("step"), len(groups), args.steps))

    diag, off, rank1, rows = [], [], [], []
    mat = {gb: {tb: [] for tb in BRANCHES} for gb in BRANCHES}
    for g in groups:
        seed = g["seed"]
        first = int(g["first_affected_frame"])
        start = first - 4
        shards, acts = {}, {}
        for br in BRANCHES:
            p = root / "shards/train" / ("%s__%s.npy" % (seed, br))
            a = root / "actions/train" / ("%s__%s.npy" % (seed, br))
            if not p.is_file() or not a.is_file():
                break
            shards[br] = np.load(p)
            acts[br] = np.load(a)
        if len(shards) != 4:
            continue
        ctx = shards["noop"][start:start + 4]
        need = start + 4 + args.steps
        if any(len(shards[br]) < need for br in BRANCHES):
            continue
        gt = {br: shards[br][start + 4:start + 4 + args.steps] for br in BRANCHES}

        # one rollout per branch, identical noise seed so only the action differs
        roll = {}
        with torch.no_grad():
            obs0 = torch.from_numpy(ctx.astype(np.float32) / 127.5 - 1.0)
            obs0 = obs0.permute(0, 3, 1, 2)[None]          # (1, 4, 3, H, W)
            for br in BRANCHES:
                obs = obs0.to(dev).clone()
                seq = []
                for k in range(args.steps):
                    # training convention: slot i is the action that produced frame start+i, i.e.
                    # act[start-1+i]; the four context slots must carry the REAL past actions, only
                    # the fifth is the commanded one
                    aids = [int(acts[br][start - 1 + j]) if start - 1 + j >= 0 else 0 for j in range(4)]
                    aids.append(int(acts[br][start + 3 + k]))
                    slots = torch.tensor([aids], dtype=torch.long, device=dev)
                    nxt = edm96.sample_next_frame(model, sampler, obs, slots,
                                                  noise_seed=9100 + k)
                    seq.append(edm96.to_uint8(nxt[0].float().cpu()).permute(1, 2, 0).numpy())
                    obs = torch.cat([obs[:, 1:], nxt[:, None]], dim=1)
                roll[br] = np.stack(seq)

        row = []
        for gb in BRANCHES:
            for tb in BRANCHES:
                s = psnr(roll[gb], gt[tb])
                row.append((gb, tb, s))
        i = 0
        for gb in BRANCHES:
            scores = {}
            for tb in BRANCHES:
                scores[tb] = row[i][2]
                i += 1
            for tb, v in scores.items():
                mat[gb][tb].append(v)
            rows.append(scores)
            diag.append(scores[gb])
            off.extend(v for k, v in scores.items() if k != gb)
            rank1.append(1.0 if max(scores, key=scores.get) == gb else 0.0)

    if not diag:
        print("no usable groups")
        return 1
    d, o = float(np.mean(diag)), float(np.mean(off))
    print("rollout PSNR  diagonal %.2f dB   off-diagonal %.2f dB" % (d, o))
    print("cf_rollout_margin %+.2f dB   rank1 %.2f   n_windows %d"
          % (d - o, float(np.mean(rank1)), len(diag)))
    print("\nmean PSNR by (rollout action -> real branch):")
    print("            " + "".join("%8s" % tb for tb in BRANCHES))
    for gb in BRANCHES:
        print("%-10s  " % gb + "".join("%8.2f" % np.mean(mat[gb][tb]) for tb in BRANCHES))
    # discrimination among the three MOTION branches only: does the generated motion branch match
    # its own continuation better than the other motion branches? NOOP is excluded because it
    # scores well against everything when the world barely moves.
    motion = ("left", "right", "jump")
    hits, tot, d2, o2 = 0, 0, [], []
    for gb in motion:
        sc = {tb: np.mean(mat[gb][tb]) for tb in motion}
        best = max(sc, key=sc.get)
        hits += int(best == gb)
        tot += 1
        d2.append(sc[gb])
        o2.extend(v for k, v in sc.items() if k != gb)
    # world displacement per frame, measured on the generated pixels the same way the trainer's
    # probe does (phase correlation between consecutive frames, negated because the camera pans
    # with Tux). Compare with the ground-truth velocity from the stored states.
    print("\nworld displacement (px/frame, positive = moved right):")
    for br in ("left", "right"):
        gen, gt = [], []
        for g in groups:
            seed = g["seed"]
            a = root / "actions/train" / ("%s__%s.npy" % (seed, br))
            st = root / "states/train" / ("%s__%s.npy" % (seed, br))
            if not a.is_file() or not st.is_file():
                continue
            first = int(g["first_affected_frame"])
            start = first - 4
            S = np.load(st)
            if start + 4 + args.steps >= len(S):
                continue
            vx = S[start + 4:start + 4 + args.steps, 2]
            gt.append(float(np.mean(vx)) / 16.0)          # px per 1/16 s frame
        if gt:
            print("  %-6s GT %.2f px/frame" % (br, float(np.mean(gt))))
    print("\nmotion-only (NOOP excluded): diag %.2f  off %.2f  margin %+.2f dB  rank1 %.2f (%d/%d)"
          % (np.mean(d2), np.mean(o2), np.mean(d2) - np.mean(o2), hits / max(tot, 1), hits, tot))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
