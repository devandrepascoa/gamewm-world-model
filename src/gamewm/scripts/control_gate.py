"""Control gate: same-context LEFT/RIGHT and JUMP/NOOP model branches.

For N held-out states we seed the model with the real 16-frame context and run
two identical rollouts that differ only in the action stream, sharing noise.
A state-regression probe (trained on real frames) measures the predicted Tux
position in the generated frames:

  left/right gate : mean x displacement has the correct sign in >=80% states
  jump gate       : JUMP raises Tux (min world y drops) and NOOP does not

NOTE: this is a *model-level* branch test (same context + same noise, different
actions).  It measures whether the model has learned the action->motion
semantics; it is not yet an engine same-state branch test.

    python -m gamewm.scripts.control_gate --ckpt data/ckpt/l1_x0_pilot2/best.pt \
        --probe data/ckpt/state_probe.pt --states 50 --out reports/control_gate.md
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from gamewm.data.dataset import WindowDataset
from gamewm.diffusion.flow import sample_chunk, target_actions
from gamewm.scripts.state_probe import NORM, Probe
from gamewm.train.loop import build_model
from gamewm.platform import describe, get_device, require_accelerator

ROOT = Path(__file__).resolve().parents[3]


def bootstrap(preds, n=1000, seed=0):
    a = np.asarray(preds, dtype=np.float64)
    if len(a) == 0:
        return [float("nan")] * 2
    rng = np.random.default_rng(seed)
    m = [rng.choice(a, size=len(a), replace=True).mean() for _ in range(n)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def probe_xy(probe, frames, dev, norm):
    """(N,3,H,W) in [-1,1] -> (N,2) world x,y."""
    with torch.no_grad():
        out = probe(frames.to(dev)).float().cpu()
    return (out[:, :2] * norm[:2].cpu()).numpy()


def pick_states(ds, C, T, chunks, n):
    need = C + chunks * T
    states = []
    for f in ds.files:
        vp = ds.valid_root / f.name if ds.valid_root else None
        if vp is None or not vp.exists():
            continue
        valid = np.load(vp, mmap_mode="r")
        clip_len = int(np.load(f, mmap_mode="r").shape[0])
        if clip_len < need:
            continue
        starts = [s for s in range(0, clip_len - need + 1) if valid[s:s + need].all()]
        if not starts:
            continue
        states.append({"file": str(f), "run": f.stem,
                       "start": int(starts[len(starts) // 2])})
        if len(states) >= n:
            break
    return states


def branch_rollout(model, ctx, actions, chunks, T, dev, seed, steps=1):
    """Free-running rollout for a fixed action stream; per-chunk shared noise."""
    C = ctx.shape[2]
    frames = [ctx]
    cur = ctx
    for k in range(chunks):
        g = torch.Generator(device="cpu").manual_seed(seed * 1000 + k)
        eps = torch.randn(1, 3, T, ctx.shape[-2], ctx.shape[-1], generator=g).to(dev)
        a = actions[None, k * T:(k + 1) * T].to(dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16,
                                             enabled=dev.type == "cuda"):
            p = sample_chunk(model, cur, steps=steps, actions=a, eps=eps)
        cur = torch.cat([cur[:, :, p.shape[2]:], p.detach().to(cur.dtype)], dim=2)
        frames.append(p.float())
    return torch.cat(frames[1:], dim=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="data/ckpt/l1_x0_pilot2/best.pt")
    ap.add_argument("--probe", default="data/ckpt/state_probe.pt")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--states", type=int, default=50)
    ap.add_argument("--chunks", type=int, default=5)
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--jump_px", type=float, default=64.0,
                    help="world-y drop considered a jump")
    ap.add_argument("--out", default="reports/control_gate.md")
    ap.add_argument("--clip-seed", type=int, default=0)
    args = ap.parse_args()

    dev = require_accelerator("control_gate")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = build_model(cfg).to(dev)
    model.load_state_dict(ck.get("ema") or ck["model"])
    model.eval()
    probe = Probe().to(dev)
    pk = torch.load(args.probe, map_location="cpu", weights_only=False)
    probe.load_state_dict(pk["model"])
    probe.eval()
    norm = pk["norm"].float()

    C, T = cfg["data"]["context"], cfg["data"]["target"]
    root = ROOT / "data" / "supertux_l1_48"
    split_dir = "train" if args.split == "val" else "test"
    ds = WindowDataset(str(root / "shards"), context=C, target=T,
                       files_split=split_dir, valid_root=str(root / "valid"),
                       valid_split=args.split, actions_root=str(root / "actions"),
                       use_event_weights=False, use_dedup=False)
    states = pick_states(ds, C, T, args.chunks, args.states)
    print(f"{len(states)} branch states, {args.chunks} chunks each")

    lr_ok, jump_ok = [], []
    rows = []
    for i, st in enumerate(states):
        f = Path(st["file"])
        clip = np.load(f, mmap_mode="r")
        s = st["start"]
        ctx_np = np.ascontiguousarray(clip[s:s + C])
        ctx = torch.from_numpy(ctx_np).permute(3, 0, 1, 2).float()[None].to(dev) / 127.5 - 1
        seed_xy = probe_xy(probe, ctx[:, :, -1], dev, norm)[0]
        n = args.chunks * T
        acts = {
            "left": torch.full((n,), 1, dtype=torch.long),
            "right": torch.full((n,), 2, dtype=torch.long),
            "jump": torch.full((n,), 4, dtype=torch.long),
            "noop": torch.zeros(n, dtype=torch.long),
        }
        preds = {}
        for name, a in acts.items():
            frames = branch_rollout(model, ctx, a, args.chunks, T, dev,
                                    args.clip_seed + i, steps=args.steps)
            xy = probe_xy(probe, frames[0].permute(1, 0, 2, 3), dev, norm)  # (n,2)
            preds[name] = xy
        dx_left = preds["left"][-2:, 0].mean() - seed_xy[0]
        dx_right = preds["right"][-2:, 0].mean() - seed_xy[0]
        # world y increases downward: jumping decreases y
        jump_drop = seed_xy[1] - preds["jump"][:, 1].min()
        noop_drop = seed_xy[1] - preds["noop"][:, 1].min()
        left_correct = bool(dx_left < 0)
        right_correct = bool(dx_right > 0)
        j = bool(jump_drop > args.jump_px and noop_drop <= args.jump_px * 0.5)
        lr_ok.append(left_correct and right_correct)
        jump_ok.append(j)
        rows.append({"run": st["run"], "start": s,
                     "dx_left": float(dx_left), "dx_right": float(dx_right),
                     "jump_drop": float(jump_drop), "noop_drop": float(noop_drop),
                     "lr_correct": bool(left_correct and right_correct),
                     "jump_correct": j})
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(states)} lr_acc {np.mean(lr_ok):.2f} "
                  f"jump_acc {np.mean(jump_ok):.2f}")

    lr_acc = float(np.mean(lr_ok)) if lr_ok else 0.0
    jump_acc = float(np.mean(jump_ok)) if jump_ok else 0.0
    result = {
        "ckpt": args.ckpt, "split": args.split, "states": len(states),
        "chunks": args.chunks, "steps": args.steps,
        "lr_accuracy": lr_acc, "lr_ci": bootstrap(lr_ok),
        "jump_accuracy": jump_acc, "jump_ci": bootstrap(jump_ok),
        "gates": {"left_right_ge_0.8": lr_acc >= 0.8,
                  "jump_ge_0.8": jump_acc >= 0.8},
        "note": "model-level same-context branches; engine same-state branch test pending",
        "rows": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(result, indent=1))
    lines = ["# Control gate (model-level branches)", "",
             f"- checkpoint `{args.ckpt}` | split {args.split} | {len(states)} states | "
             f"{args.chunks} chunks | {args.steps} sampler step",
             f"- LEFT/RIGHT accuracy: **{lr_acc:.2%}** (95% CI "
             f"{result['lr_ci'][0]:.2f}-{result['lr_ci'][1]:.2f})",
             f"- JUMP/NOOP accuracy: **{jump_acc:.2%}** (95% CI "
             f"{result['jump_ci'][0]:.2f}-{result['jump_ci'][1]:.2f})",
             "", f"Gates (>=80%): {json.dumps(result['gates'])}",
             "", "Note: model-level branches; engine same-state branch test pending."]
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
