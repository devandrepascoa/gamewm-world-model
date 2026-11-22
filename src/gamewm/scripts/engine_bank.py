"""Engine same-state branch gate, split into a cached data bank + fast scoring.

    python -m gamewm.scripts.engine_bank build --states 60 --workers 12 \
        --out data/engine_bank/l1_branch_bank.npz
    python -m gamewm.scripts.engine_bank score --bank data/engine_bank/l1_branch_bank.npz \
        --ckpt data/ckpt/l1_t1_ad10/best.pt --out reports/engine2_ad10.md

The expensive part (launching the real game engine for 4 branches per state) is
done once and cached; scoring a checkpoint against the bank takes seconds.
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

from gamewm.diffusion.flow import sample_chunk
from gamewm.platform import describe, get_device, require_accelerator

ROOT = Path(__file__).resolve().parents[3]
LEVEL = "data/levels/world1/welcome_antarctica.stl"
MASK = {"left": 1, "right": 2, "jump": 4, "noop": 0}
PREFIX_MIN, PREFIX_STEP = 60, 2
BRANCH_LEN = 60
PX_PER_UNIT = 0.15  # 48 px per 320 world units
BRANCHES = ("left", "right", "jump", "noop")


def write_script(path, prefix_len, branch_mask, branch_len, prefix_mask=2):
    right_until = max(1, prefix_len - 20)
    lines = []
    for f in range(1, prefix_len + 1):
        lines.append(f"{f} {prefix_mask if f <= right_until else MASK['noop']}")
    for f in range(prefix_len + 1, prefix_len + branch_len + 1):
        lines.append(f"{f} {branch_mask}")
    path.write_text("\n".join(lines) + "\n")


def run_branch(workdir, prefix_len, branch_mask, branch_len, tag, turbo=120, prefix_mask=2):
    d = Path(workdir) / tag
    d.mkdir(parents=True, exist_ok=True)
    script = d / "script.txt"
    write_script(script, prefix_len, branch_mask, branch_len, prefix_mask)
    frames = prefix_len + branch_len + 2
    duration = frames / (turbo / 3.0) + 1.0  # turbo/3 captured fps at 20 fps sim
    cmd = [
        sys.executable, str(ROOT / "supertux_bot" / "session.py"),
        "--level", LEVEL, "--offscreen", "--turbo-hz", str(turbo), "--fps", "20",
        "--width", "48", "--height", "36", "--duration", str(duration),
        "--script-file", str(script), "--capture", str(d / "video.mp4"),
        "--logdir", str(d / "log"),
    ]
    subprocess.run(cmd, timeout=duration + 90, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, check=False)
    cap = cv2.VideoCapture(str(d / "video.mp4"))
    vids = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        vids.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    tele = []  # x, y, on_ground, mask
    ac = d / "log" / "actions.csv"
    if ac.exists():
        for ln in ac.read_text().splitlines()[1:]:
            p = ln.split(",")
            if len(p) >= 7:
                tele.append([float(p[2]), float(p[3]), float(p[6]), float(p[1])])
    return np.array(vids, np.uint8), np.array(tele, np.float32)


def first_branch_frame(tele, P, branch_mask, K):
    for f in range(P, min(len(tele) - K, P + 40)):
        if int(tele[f, 3]) == branch_mask:
            return f
    return None


def bg_shift(frames):
    if len(frames) < 2:
        return 0.0, 0.0
    gs = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) for f in frames]
    sdx = sdy = 0.0
    for a, b in zip(gs[:-1], gs[1:]):
        (dx, dy), _ = cv2.phaseCorrelate(a, b)
        sdx += dx
        sdy += dy
    return float(sdx), float(sdy)


def build(args):
    work = Path(tempfile.mkdtemp(prefix="engine_bank_"))
    step = int(getattr(args, "prefix_step", PREFIX_STEP))
    base = PREFIX_MIN + int(getattr(args, "prefix_start", 0)) * step
    plans = [{"id": i, "prefix": base + i * step} for i in range(args.states)]

    pfx = MASK["left"] if args.prefix_dir == "left" else MASK["right"]
    def one(item):
        d = work / f"s{item['id']}"
        out = {}
        for tag, mask in (("left", MASK["left"]), ("right", MASK["right"]),
                          ("jump", MASK["jump"]), ("noop", MASK["noop"])):
            out[tag] = run_branch(d, item["prefix"], mask, args.branch_len, tag,
                                  turbo=args.turbo, prefix_mask=pfx)
        return item, out

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for item, out in ex.map(one, plans):
            P = item["prefix"]
            vids_l, tel_l = out["left"][0], out["left"][1]
            vids_r, tel_r = out["right"][0], out["right"][1]
            vids_j, tel_j = out["jump"][0], out["jump"][1]
            vids_n, tel_n = out["noop"][0], out["noop"][1]
            K = args.branch_len
            b_l = first_branch_frame(tel_l, P, MASK["left"], K)
            b_j = first_branch_frame(tel_j, P, MASK["jump"], K)
            if b_l is None or b_j is None:
                continue
            C = args.context
            if b_l - C < 0 or b_l + K > len(tel_l) or b_l + K > len(vids_l):
                continue
            n0 = min(len(tel_l), len(tel_r), b_l)
            pref_err = float(np.abs(tel_l[1:n0, 0] - tel_r[1:n0, 0]).max()) if n0 > 2 else 999
            gt_dx_l = float(tel_l[b_l + K - 1, 0] - tel_l[b_l - 1, 0])
            gt_dx_r = float(tel_r[b_l + K - 1, 0] - tel_r[b_l - 1, 0]) \
                if b_l + K - 1 < len(tel_r) else 999.0
            gt_jump = float(tel_j[b_j, 1] - tel_j[b_j:min(len(tel_j), b_j + 30), 1].min())
            gt_noop = float(tel_n[b_j, 1] - tel_n[b_j:min(len(tel_n), b_j + 30), 1].min()) \
                if b_j < len(tel_n) else 999.0
            ctx = np.ascontiguousarray(vids_l[b_l - C:b_l])
            branches = {}
            for tag, vids in (("left", vids_l), ("right", vids_r),
                              ("jump", vids_j), ("noop", vids_n)):
                if b_l + K > len(vids):
                    continue
                branches[tag] = np.ascontiguousarray(vids[b_l:b_l + K])
            if len(branches) != 4:
                continue
            settled = tel_l[b_l - 1] if b_l - 1 < len(tel_l) else tel_l[-1]
            vel = float(tel_l[b_l - 1, 0] - tel_l[max(0, b_l - 6), 0]) / 5.0
            results.append({
                "id": item["id"], "prefix": P, "branch": b_l,
                "prefix_err": pref_err,
                "gt_dx_left": gt_dx_l, "gt_dx_right": gt_dx_r,
                "gt_jump": gt_jump, "gt_noop": gt_noop,
                "state_x": float(settled[0]), "state_y": float(settled[1]),
                "on_ground": float(settled[2]), "vel_x": vel,
                "ctx": ctx,
                "frames": {k: v for k, v in branches.items()},
            })
            if (len(results)) % 5 == 0:
                print(f"  built {len(results)}/{args.states}", flush=True)

    if not results:
        sys.exit("no states built")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "ctx": np.stack([r["ctx"] for r in results]),
        "prefix": np.array([r["prefix"] for r in results], np.int32),
        "branch": np.array([r["branch"] for r in results], np.int32),
        "prefix_err": np.array([r["prefix_err"] for r in results], np.float32),
        "state_x": np.array([r["state_x"] for r in results], np.float32),
        "state_y": np.array([r["state_y"] for r in results], np.float32),
        "on_ground": np.array([r["on_ground"] for r in results], np.float32),
        "vel_x": np.array([r["vel_x"] for r in results], np.float32),
        "gt_dx_left": np.array([r["gt_dx_left"] for r in results], np.float32),
        "gt_dx_right": np.array([r["gt_dx_right"] for r in results], np.float32),
        "gt_jump": np.array([r["gt_jump"] for r in results], np.float32),
        "gt_noop": np.array([r["gt_noop"] for r in results], np.float32),
    }
    for tag in BRANCHES:
        payload[f"frames_{tag}"] = np.stack([np.asarray(r["frames"][tag]) for r in results])
    meta = {"states": len(results), "branch_len": args.branch_len,
            "context": args.context, "turbo": args.turbo, "level": LEVEL,
            "px_per_unit": PX_PER_UNIT}
    payload["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(out, **payload)
    (out.with_suffix(".json")).write_text(json.dumps(meta, indent=1))
    print(f"bank: {len(results)} states -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


def probe_rollouts(model, ctx, actions, chunks, T, dev, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    eps = torch.randn(1, 3, T, 36, 48, generator=g).to(dev)
    cur = ctx
    parts = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16,
                                         enabled=dev.type == "cuda"):
        for k in range(chunks):
            a = actions[:, k * T:(k + 1) * T].to(dev)
            p = sample_chunk(model, cur, steps=1, actions=a, eps=eps)
            parts.append(p.float())
            cur = torch.cat([cur[:, :, p.shape[2]:], p.detach()], dim=2)
    frames = torch.cat(parts, dim=2)[0].permute(1, 0, 2, 3)
    return ((frames.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8) \
        .permute(0, 2, 3, 1).cpu().numpy()


def bootstrap(preds, n=1000, seed=0):
    a = np.asarray(preds, float)
    if len(a) == 0:
        return [float("nan")] * 2
    rng = np.random.default_rng(seed)
    m = [rng.choice(a, size=len(a), replace=True).mean() for _ in range(n)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def score(args):
    from gamewm.train.loop import build_model

    dev = require_accelerator("engine_bank")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = build_model(cfg).to(dev)
    model.load_state_dict(ck.get("ema") or ck["model"])
    model.eval()
    C, T = cfg["data"]["context"], cfg["data"]["target"]
    bank = np.load(args.bank, allow_pickle=False)
    meta = json.loads(str(bank["meta"]))
    K, chunks = meta["branch_len"], meta["branch_len"] // cfg["data"]["target"]
    scale = meta["px_per_unit"]
    n = int(meta["states"])
    rows = []
    for i in range(n):
        ctx_np = bank["ctx"][i]
        if ctx_np.shape[0] < C:
            continue
        ctx = torch.from_numpy(ctx_np[-C:].copy()).permute(3, 0, 1, 2).float()[None].to(dev) / 127.5 - 1
        acts = {tag: torch.full((1, chunks * T), MASK[tag], dtype=torch.long)
                for tag in BRANCHES}
        shift = {}
        for tag in BRANCHES:
            frames = probe_rollouts(model, ctx, acts[tag], chunks, T, dev, 7919 + i)
            shift[tag] = bg_shift(list(frames))
        mdx_left = float(-shift["left"][0])
        mdx_right = float(-shift["right"][0])
        mjump = float(shift["jump"][1])
        mnoop = float(shift["noop"][1])
        gt_dx_l = float(bank["gt_dx_left"][i])
        gt_dx_r = float(bank["gt_dx_right"][i])
        gt_jump = float(bank["gt_jump"][i])
        gt_noop = float(bank["gt_noop"][i])
        exp_l, exp_r = abs(gt_dx_l) * scale, abs(gt_dx_r) * scale
        elig_lr = gt_dx_l < -64.0 and gt_dx_r > 64.0
        elig_j = gt_jump > 25.0 and gt_noop < 12.0
        ok_lr = (mdx_left < 0 and mdx_right > 0
                 and abs(mdx_left) >= 0.5 * exp_l
                 and abs(mdx_right) >= 0.5 * exp_r) if elig_lr else None
        ok_j = (mjump > mnoop + 1.5) if elig_j else None
        rows.append({"id": i, "prefix": int(bank["prefix"][i]),
                     "gt_dx_left": gt_dx_l, "gt_dx_right": gt_dx_r,
                     "gt_jump": gt_jump, "gt_noop": gt_noop,
                     "exp_left_px": exp_l, "exp_right_px": exp_r,
                     "model_dx_left": mdx_left, "model_dx_right": mdx_right,
                     "model_jump": mjump, "model_noop": mnoop,
                     "eligible_lr": bool(elig_lr), "eligible_jump": bool(elig_j),
                     "lr_correct": ok_lr, "jump_correct": ok_j})
    if args.neutral_actions:
        for i in range(n):
            ctx_np = bank["ctx"][i]
            if ctx_np.shape[0] < C:
                continue
            ctx = torch.from_numpy(ctx_np[-C:].copy()).permute(3, 0, 1, 2).float()[None].to(dev) / 127.5 - 1
            zero = torch.zeros((1, chunks * T), dtype=torch.long)
            frames = probe_rollouts(model, ctx, zero, chunks, T, dev, 7919 + i)
            dx, dy = bg_shift(list(frames))
            rows[i]["model_zero_dx"] = float(-dx)
            rows[i]["model_zero_dy"] = float(dy)
    lr = [r["lr_correct"] for r in rows if r["lr_correct"] is not None]
    jp = [r["jump_correct"] for r in rows if r["jump_correct"] is not None]
    lr_acc = float(np.mean(lr)) if lr else 0.0
    jp_acc = float(np.mean(jp)) if jp else 0.0
    res = {"ckpt": args.ckpt, "bank": args.bank, "states": len(rows),
           "lr_states": len(lr), "jump_states": len(jp),
           "lr_accuracy": lr_acc, "lr_ci": bootstrap(lr),
           "jump_accuracy": jp_acc, "jump_ci": bootstrap(jp),
           "gates": {"left_right_ge_0.8": lr_acc >= 0.8,
                     "jump_ge_0.8": jp_acc >= 0.8},
           "rows": rows}
    op = Path(args.out)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.with_suffix(".json").write_text(json.dumps(res, indent=1))
    lines = ["# Engine same-state control gate (cached bank)", "",
             f"- ckpt `{args.ckpt}` | {len(rows)} states | eligible LR {len(lr)}, "
             f"JUMP {len(jp)}",
             f"- LEFT/RIGHT accuracy: **{lr_acc:.1%}** (95% CI "
             f"{res['lr_ci'][0]:.2f}-{res['lr_ci'][1]:.2f})",
             f"- JUMP/NOOP accuracy: **{jp_acc:.1%}** (95% CI "
             f"{res['jump_ci'][0]:.2f}-{res['jump_ci'][1]:.2f})",
             f"- gates: {json.dumps(res['gates'])}", ""]
    op.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--states", type=int, default=60)
    b.add_argument("--workers", type=int, default=12)
    b.add_argument("--branch-len", type=int, default=60)
    b.add_argument("--context", type=int, default=16)
    b.add_argument("--turbo", type=int, default=120)
    b.add_argument("--out", default="data/engine_bank/l1_branch_bank.npz")
    b.add_argument("--prefix-dir", default="right", choices=["left", "right"])
    b.add_argument("--prefix-step", type=int, default=2,
                   help="frames between prefixes; larger = more distinct settled states")
    b.add_argument("--prefix-start", type=int, default=0,
                   help="offset in prefix units for disjoint fresh banks")
    b.set_defaults(func=build)
    s = sub.add_parser("score")
    s.add_argument("--bank", default="data/engine_bank/l1_branch_bank.npz")
    s.add_argument("--ckpt", required=True)
    s.add_argument("--out", default="reports/engine_bank_gate.md")
    s.add_argument("--neutral-actions", action="store_true")
    s.set_defaults(func=score)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
