#!/usr/bin/env python3
"""Evaluate an EDM96 checkpoint: GT-action rollouts (1/3/5 s), PSNR, GT|model videos,
and a fixed-context LEFT/RIGHT/JUMP/NOOP differential (phase-correlation diagnostic)."""
import argparse, json, os, subprocess
from pathlib import Path

import cv2
import numpy as np
import torch

from gamewm.models.edm96 import build_denoiser, build_sampler, sample_next_frame, to_uint8
from gamewm.data.native96 import Native96

G = Path(os.environ.get("GAMEWM_ROOT", Path.cwd()))
DATA = G / "data" / "supertux_l1_96_16"


def load_model(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_denoiser(device=dev)
    state = ck.get("ema") or ck.get("model")
    model.load_state_dict({k: v.to(dev) if torch.is_tensor(v) else v for k, v in state.items()}, strict=True)
    model.eval()
    return model, int(ck.get("step", -1))


def run_rollout(model, sampler, frames, actions, start, horizon, steps):
    obs = torch.from_numpy(frames[start - 4:start]).float().permute(0, 3, 1, 2)[None] / 127.5 - 1
    obs = obs.to(next(model.parameters()).device)
    out = []
    for i in range(horizon):
        t = start + i
        slots = torch.from_numpy(actions[t - 5:t].astype(np.int64))[None].to(obs.device)
        nxt = sample_next_frame(model, sampler, obs, slots, noise_seed=1234 + i)
        out.append(nxt[0].detach())
        obs = torch.cat([obs[:, 1:], nxt[:, None]], dim=1)
    return torch.stack(out)  # (H,3,64,96)


STABILITY_BANDS = ((0, 16), (16, 48), (48, 80), (33, 48), (65, 80))
STABILITY_RESETS = (32, 64)


def run_stability(model, sampler, frames, actions, start, horizon, steps,
                  resets=STABILITY_RESETS, bands=STABILITY_BANDS):
    """Paired free vs teacher-forced-reset rollouts over the same GT actions.

    The reset arm replaces the 4-frame history with GROUND-TRUTH frames at t in ``resets``
    (t = 32 and t = 64 for the 5 s horizon), so the late bands 33-48 and 65-80 measure how much
    of the late error is accumulated drift versus an unrecoverable collapse.  Returns MSE per
    band for both arms plus the reset/free ratio (<= 1.5 required by the stability gate).
    """
    dev = next(model.parameters()).device

    def gt_ctx(t):
        return (torch.from_numpy(frames[t - 4:t]).float().permute(0, 3, 1, 2)[None]
                / 127.5 - 1).to(dev)

    obs_free = gt_ctx(start)
    obs_reset = gt_ctx(start)
    free, resets_out = [], []
    for i in range(horizon):
        t = start + i
        slots = torch.from_numpy(actions[t - 5:t].astype(np.int64))[None].to(dev)
        f = sample_next_frame(model, sampler, obs_free, slots, noise_seed=1234 + i)
        obs_free = torch.cat([obs_free[:, 1:], f[:, None]], dim=1)
        free.append(f[0].detach())
        if i in resets:          # relative to the rollout start (i=32, i=64)
            obs_reset = gt_ctx(t)
        r = sample_next_frame(model, sampler, obs_reset, slots, noise_seed=1234 + i)
        obs_reset = torch.cat([obs_reset[:, 1:], r[:, None]], dim=1)
        resets_out.append(r[0].detach())
    gt = (torch.from_numpy(frames[start:start + horizon]).float().permute(0, 3, 1, 2)
          / 127.5 - 1)
    gf, gr = torch.stack(free), torch.stack(resets_out)
    gt = gt.to(gf.device)
    out = {}
    for lo, hi in bands:
        if hi > horizon:
            continue
        mf = float(((gf[lo:hi] - gt[lo:hi]) ** 2).mean())
        mr = float(((gr[lo:hi] - gt[lo:hi]) ** 2).mean())
        out["mse_free_%d_%d" % (lo, hi)] = mf
        out["mse_reset_%d_%d" % (lo, hi)] = mr
        out["free_over_reset_%d_%d" % (lo, hi)] = mf / max(mr, 1e-12)
    return out


def psnr(a, b):
    mse = float(((a - b) ** 2).mean())
    return 10 * np.log10(4.0 / max(mse, 1e-12)), mse


def save_video(gt, model_frames, path, fps=16, label=("GT", "MODEL")):
    h, w = gt.shape[1:3]
    frames = []
    for g, m in zip(gt, model_frames):
        g8 = to_uint8(g.cpu()).permute(1, 2, 0).numpy()
        m8 = to_uint8(m.cpu()).permute(1, 2, 0).numpy()
        pair = np.concatenate([g8, m8], axis=1)
        pair = cv2.copyMakeBorder(pair, 12, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))
        cv2.putText(pair, label[0], (2, 9), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        cv2.putText(pair, label[1], (w + 2, 9), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        frames.append(pair)
    hh, ww = frames[0].shape[:2]
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{ww}x{hh}", "-framerate", str(fps), "-i", "-", "-c:v", "libx264",
           "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p", str(path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR).tobytes())
    p.stdin.close(); p.wait()


def phase_dx(a, b):
    ga = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float32)
    (dx, dy), _ = cv2.phaseCorrelate(ga, gb)
    return float(dx), float(dy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--horizons", default="16,48,80")
    ap.add_argument("--n-windows", type=int, default=6)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stability", action="store_true",
                    help="also run paired free/reset 5 s rollouts (late-band MSE + ratio)")
    args = ap.parse_args()
    dev = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    out = Path(args.out) if args.out else (G / "reports" / ("edm96_eval_" + Path(args.ckpt).parent.name))
    out.mkdir(parents=True, exist_ok=True)
    model, step = load_model(args.ckpt, dev)
    sampler = build_sampler(model, steps=args.steps)
    man = json.loads((DATA / "manifest.json").read_text())
    cohorts = DATA / "cohorts.json"
    if cohorts.is_file():
        runs = list(json.loads(cohorts.read_text()).get("eval") or [])
    else:
        runs = []
    if not runs:
        runs = [e["name"] for e in man["levels"] if e["split"] == "test"]
    rng = np.random.default_rng(args.seed)
    horizons = [int(x) for x in args.horizons.split(",")]
    H = max(horizons)
    results = {"ckpt": str(args.ckpt), "step": step, "steps": args.steps,
               "horizons": horizons, "windows": [], "action_diff": {}}
    picked = 0
    for name in runs:
        if picked >= args.n_windows:
            break
        try:
            frames = np.load(DATA / "shards" / "test" / f"{name}.npy")
            acts = np.load(DATA / "actions" / "test" / f"{name}.npy")
            mixed = np.load(DATA / "mixed" / "test" / f"{name}.npy")
            valid = np.load(DATA / "valid" / "test" / f"{name}.npy")
        except FileNotFoundError:
            continue
        start = None
        for cand in range(8, len(frames) - H - 1):
            if not valid[cand - 4:cand + H].all():
                continue
            if mixed[cand - 5:cand + H].any():
                continue
            start = cand
            break
        if start is None:
            continue
        gen = run_rollout(model, sampler, frames, acts, start, H, args.steps)
        gt = torch.from_numpy(frames[start:start + H]).float().permute(0, 3, 1, 2) / 127.5 - 1
        row = {"name": name, "start": int(start)}
        prev = 0
        for h in horizons:
            if h > prev:
                p, mse = psnr(gen[prev:h].cpu(), gt[prev:h])
                row[f"band_{prev}_{h}_psnr"] = round(p, 3)
                row[f"band_{prev}_{h}_mse"] = mse
            prev = h
        for h in horizons:
            p, mse = psnr(gen[:h].cpu(), gt[:h])
            row[f"cum_{int(h/16)}s_psnr"] = round(p, 3)
            row[f"cum_{int(h/16)}s_mse"] = mse
        if args.stability:
            st = run_stability(model, sampler, frames, acts, start, min(H, 80), args.steps)
            row.update(st)
            results.setdefault("stability", []).append(dict(st, name=name, start=int(start)))
        results["windows"].append(row)
        save_video(gt[:H], gen, out / f"compare_{name}.mp4", fps=16)
        picked += 1
    # action differential on the first usable context
    ids = {"LEFT": 1 * 4, "RIGHT": 2 * 4, "JUMP": 1 * 2, "NOOP": 0}
    diffs = {}
    for name in runs:
        try:
            frames = np.load(DATA / "shards" / "test" / f"{name}.npy")
            acts = np.load(DATA / "actions" / "test" / f"{name}.npy")
        except FileNotFoundError:
            continue
        t = 10
        if len(frames) < t + 8:
            continue
        for label, aid in ids.items():
            obs = torch.from_numpy(frames[t - 4:t]).float().permute(0, 3, 1, 2)[None] / 127.5 - 1
            obs = obs.to(dev)
            dxs, dys = [], []
            prod_hist = [int(acts[t - 5 + j]) for j in range(4)]
            prev = None
            for i in range(8):
                slots = torch.tensor([prod_hist[-4:] + [aid]], dtype=torch.long).to(dev)
                prod_hist.append(int(aid))
                nxt = sample_next_frame(model, sampler, obs, slots, noise_seed=999 + i)
                arr = to_uint8(nxt[0].cpu()).permute(1, 2, 0).numpy()
                if prev is not None:
                    dx, dy = phase_dx(prev, arr); dxs.append(dx); dys.append(dy)
                prev = arr
                obs = torch.cat([obs[:, 1:], nxt[:, None]], dim=1)
            diffs[label] = {"dx_mean": float(np.mean(dxs)) if dxs else 0.0,
                            "dy_mean": float(np.mean(dys)) if dys else 0.0,
                            "dx_sum": float(np.sum(dxs)) if dxs else 0.0,
                            "dy_sum": float(np.sum(dys)) if dys else 0.0}
        break
    results["action_diff"] = diffs
    if results.get("stability"):
        keys = [k for k in results["stability"][0]
                if k.startswith(("mse_", "free_over_reset_"))]
        results["stability_summary"] = {
            k: float(np.mean([r[k] for r in results["stability"]])) for k in keys}
    (out / "results.json").write_text(json.dumps(results, indent=1))
    print(json.dumps({k: results[k] for k in ("step", "windows", "action_diff")}, indent=1)[:2000])


if __name__ == "__main__":
    main()
