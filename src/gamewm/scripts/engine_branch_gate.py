"""Engine same-state branch gate.

Runs the real instrumented SuperTux engine twice from the same spawn with an
identical scripted action prefix.  At the branch frame one run presses LEFT and
the other RIGHT (or JUMP vs NOOP), so the engine telemetry tells us what *should*
happen while the model rollout from the same seed frames shows what it predicts.

This replaces the model-only probe gate for the 100k go/no-go; the probe is still
used as the measurement instrument on generated frames, but eligibility and the
expected sign come from engine telemetry.

    python -m gamewm.scripts.engine_branch_gate --ckpt data/ckpt/l1_x0_pilot2/best.pt \
        --probe data/ckpt/state_probe.pt --states 12 --out reports/engine_gate.md
"""

import argparse
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from gamewm.data.dataset import WindowDataset
from gamewm.diffusion.flow import sample_chunk, target_actions
from gamewm.scripts.state_probe import NORM, Probe
from gamewm.train.loop import build_model
from gamewm.platform import describe, get_device, require_accelerator

ROOT = Path(__file__).resolve().parents[3]
LEVEL = "data/levels/world1/welcome_antarctica.stl"
MASK = {"left": 1, "right": 2, "jump": 4, "noop": 0}


def write_script(path, prefix_len, branch_mask, branch_len):
    """Mask per frame: deterministic prefix, then hold branch mask."""
    lines = []
    right_until = max(1, prefix_len - 20)
    for f in range(1, prefix_len + 1):
        mask = MASK["right"] if f <= right_until else MASK["noop"]
        lines.append(f"{f} {mask}")
    for f in range(prefix_len + 1, prefix_len + branch_len + 1):
        lines.append(f"{f} {branch_mask}")
    path.write_text("\n".join(lines) + "\n")


def run_branch(workdir, prefix_len, branch_mask, branch_len, tag):
    d = Path(workdir) / tag
    d.mkdir(parents=True, exist_ok=True)
    script = d / "script.txt"
    write_script(script, prefix_len, branch_mask, branch_len)
    frames = prefix_len + branch_len + 2
    duration = frames / 20.0 + 2.0
    cmd = [
        sys.executable, str(ROOT / "supertux_bot" / "session.py"),
        "--level", LEVEL, "--offscreen", "--turbo-hz", "60", "--fps", "20",
        "--width", "48", "--height", "36", "--duration", str(duration),
        "--script-file", str(script), "--capture", str(d / "video.mp4"),
        "--logdir", str(d / "log"),
    ]
    subprocess.run(cmd, timeout=duration + 60, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, check=False)
    cap = cv2.VideoCapture(str(d / "video.mp4"))
    vids = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        vids.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    states, masks = [], []
    ac = d / "log" / "actions.csv"
    if ac.exists():
        for ln in ac.read_text().splitlines()[1:]:
            parts = ln.split(",")
            if len(parts) >= 7:
                states.append([float(parts[2]), float(parts[3])])
                masks.append(int(parts[1]))
    return np.array(vids, np.uint8), np.array(states), np.array(masks)


def bg_shift(frames):
    """Cumulative background shift via phase correlation (camera tracks player).

    Player world displacement is approximately -sum_dx; a jump shows as
    positive sum_dy (background moves down while the camera follows Tux up).
    """
    if len(frames) < 2:
        return 0.0, 0.0
    gs = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) for f in frames]
    sdx = sdy = 0.0
    for a, b in zip(gs[:-1], gs[1:]):
        (dx, dy), _ = cv2.phaseCorrelate(a, b)
        sdx += dx
        sdy += dy
    return float(sdx), float(sdy)


def probe_xy(probe, frames, dev, norm):
    with torch.no_grad():
        out = probe(frames.to(dev)).float().cpu()
    return (out[:, :2] * norm[:2].cpu()).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="data/ckpt/l1_x0_pilot2/best.pt")
    ap.add_argument("--probe", default="data/ckpt/state_probe.pt")
    ap.add_argument("--states", type=int, default=60)
    ap.add_argument("--prefix-min", type=int, default=60)
    ap.add_argument("--prefix-max", type=int, default=158)
    ap.add_argument("--branch-len", type=int, default=100)
    ap.add_argument("--chunks", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default="reports/engine_gate.md")
    args = ap.parse_args()

    dev = require_accelerator("engine_branch_gate")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = build_model(cfg).to(dev)
    model.load_state_dict(ck.get("ema") or ck["model"])
    model.eval()
    C, T = cfg["data"]["context"], cfg["data"]["target"]
    probe = Probe().to(dev)
    pk = torch.load(args.probe, map_location="cpu", weights_only=False)
    probe.load_state_dict(pk["model"])
    probe.eval()
    norm = pk["norm"].float()

    work = Path(tempfile.mkdtemp(prefix="engine_branch_"))
    plan = []
    for i in range(args.states):
        prefix = args.prefix_min + (i * 2) % max(1, args.prefix_max - args.prefix_min + 1)
        plan.append({"id": i, "prefix": prefix})

    def build(item):
        d = work / f"s{item['id']}"
        lr = {}
        for tag, mask in (("left", MASK["left"]), ("right", MASK["right"]),
                          ("jump", MASK["jump"]), ("noop", MASK["noop"])):
            lr[tag] = run_branch(d, item["prefix"], mask, args.branch_len, tag)
        return item, lr

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for item, lr in ex.map(build, plan):
            P = item["prefix"]
            vids_l, st_l, mk_l = lr["left"]
            vids_r, st_r, mk_r = lr["right"]
            _, st_j, _ = lr["jump"]
            _, st_n, _ = lr["noop"]
            K = args.branch_len
            # first frame where the branch mask was actually applied by the bot
            branch = None
            for f in range(P, min(len(mk_l), len(st_l) - K)):
                if mk_l[f] == MASK["left"]:
                    branch = f
                    break
            if branch is None or branch < C or len(vids_l) < branch + K:
                continue
            b0 = branch - 1
            gt_dx_left = float(st_l[b0 + K, 0] - st_l[b0, 0])
            gt_dx_right = float(st_r[b0 + K, 0] - st_r[b0, 0]) if b0 + K < len(st_r) else 999.0
            gt_jump = float(st_j[b0, 1] - st_j[b0:min(len(st_j), b0 + 30), 1].min())
            gt_noop = float(st_n[b0, 1] - st_n[b0:min(len(st_n), b0 + 30), 1].min())
            pref_err = float(np.abs(st_l[1:b0, 0] - st_r[1:b0, 0]).max()) if b0 > 2 else 999
            gt_px = float(-bg_shift(list(vids_l[b0:b0 + K]))[0])  # same metric as model
            ctx = vids_l[branch - C:branch]
            if len(ctx) < C:
                continue
            ctx_t = torch.from_numpy(np.ascontiguousarray(ctx)).permute(3, 0, 1, 2).float()[None].to(dev) / 127.5 - 1
            chunks = args.chunks or max(2, K // T)
            n = chunks * T
            preds = {}
            for tag, mask in (("left", MASK["left"]), ("right", MASK["right"]),
                              ("jump", MASK["jump"]), ("noop", MASK["noop"])):
                acts = torch.full((1, n), mask, dtype=torch.long).to(dev)
                g = torch.Generator(device="cpu").manual_seed(7000 + item["id"])
                eps = torch.randn(1, 3, T, 36, 48, generator=g).to(dev)
                cur = ctx_t
                parts = []
                for k in range(chunks):
                    a = acts[:, k * T:(k + 1) * T]
                    pp = sample_chunk(model, cur, steps=1, actions=a, eps=eps)
                    parts.append(pp.float())
                    cur = torch.cat([cur[:, :, pp.shape[2]:], pp.detach()], dim=2)
                frames = torch.cat(parts, dim=2)[0].permute(1, 0, 2, 3)
                arr = ((frames.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8) \
                    .permute(0, 2, 3, 1).cpu().numpy()
                preds[tag] = bg_shift(list(arr))
            mdx_left = float(-preds["left"][0])
            mdx_right = float(-preds["right"][0])
            mjump = float(preds["jump"][1])
            mnoop = float(preds["noop"][1])

            scale_px = 0.15
            exp_left = abs(gt_dx_left) * scale_px
            exp_right = abs(gt_dx_right) * scale_px
            gt_px = gt_dx_left * scale_px
            eligible_lr = (gt_dx_left < -64.0 and gt_dx_right > 64.0)
            eligible_jump = gt_jump > 25.0 and gt_noop < 12.0
            ok_lr = (mdx_left < 0 and mdx_right > 0
                     and abs(mdx_left) >= 0.5 * exp_left
                     and abs(mdx_right) >= 0.5 * exp_right) if eligible_lr else None
            ok_jump = (mjump > mnoop + 1.5) if eligible_jump else None
            results.append({
                "id": item["id"], "prefix": P, "prefix_state_err": pref_err,
                "gt_dx_left": gt_dx_left, "gt_dx_right": gt_dx_right,
                "gt_jump": gt_jump, "gt_noop": gt_noop, "gt_px": gt_px,
                "model_dx_left": mdx_left, "model_dx_right": mdx_right,
                "model_jump": mjump, "model_noop": mnoop,
                "eligible_lr": bool(eligible_lr), "eligible_jump": bool(eligible_jump),
                "lr_correct": ok_lr, "jump_correct": ok_jump,
            })
            print(f"[{len(results)}/{args.states}] P={P} prefix_err={pref_err:.2f} "
                  f"gtLR=({gt_dx_left:.0f},{gt_dx_right:.0f}) "
                  f"modelLR=({mdx_left:.0f},{mdx_right:.0f}) "
                  f"gtJ={gt_jump:.0f} modelJ={mjump:.0f}")

    lr = [r for r in results if r["eligible_lr"] and r["lr_correct"] is not None]
    jp = [r for r in results if r["eligible_jump"] and r["jump_correct"] is not None]
    lr_acc = float(np.mean([r["lr_correct"] for r in lr])) if lr else 0.0
    jp_acc = float(np.mean([r["jump_correct"] for r in jp])) if jp else 0.0
    out = {"ckpt": args.ckpt, "states": len(results), "lr_states": len(lr),
           "jump_states": len(jp), "lr_accuracy": lr_acc, "jump_accuracy": jp_acc,
           "gates": {"left_right_ge_0.8": lr_acc >= 0.8, "jump_ge_0.8": jp_acc >= 0.8},
           "rows": results}
    op = Path(args.out)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.with_suffix(".json").write_text(json.dumps(out, indent=1))
    lines = ["# Engine same-state branch gate", "",
             f"- ckpt `{args.ckpt}` | states {len(results)} (LR eligible {len(lr)}, "
             f"jump eligible {len(jp)})",
             f"- LEFT/RIGHT accuracy: **{lr_acc:.2%}**",
             f"- JUMP/NOOP accuracy: **{jp_acc:.2%}**",
             f"- gates: {json.dumps(out['gates'])}", ""]
    op.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
