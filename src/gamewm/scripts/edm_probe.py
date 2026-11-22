"""Probe for the EDM U-Net pilot: latency, one-step PSNR, action differential, rollouts."""
import argparse
import glob
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.environ.get("GAMEWM_SRC", "src"))
from gamewm.models.edm_unet import EDMUNet  # noqa: E402

PAD_H = 40
M = {"left": 1, "right": 2, "jump": 4, "noop": 0}


def pad_t(x):
    if x.shape[-2] == PAD_H:
        return x
    return F.pad(x, (0, 0, 0, PAD_H - x.shape[-2]), mode="replicate")


def to_model(frames_u8):
    # (T,H,W,3) uint8 -> (1,T,3,Hpad,W) float
    x = torch.from_numpy(frames_u8).permute(0, 3, 1, 2).float() / 127.5 - 1.0
    return pad_t(x)[None]


def load_model(ckpt, dev):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = ck.get("ema") or ck["model"]
    model = EDMUNet(resolution=(PAD_H, 48), context=4).to(dev)
    model.load_state_dict(sd)
    model.eval()
    return model


def sigma_schedule(steps, dev):
    rho, smin, smax = 7.0, 0.002, 5.0
    i = torch.arange(steps + 1, device=dev, dtype=torch.float32)
    s = (smax ** (1 / rho) + i / steps * (smin ** (1 / rho) - smax ** (1 / rho))) ** rho
    return s


@torch.no_grad()
def sample_frame(model, hist, act_ids, steps, dev, seed=7919, sigma_data=0.5):
    # hist: (1, 4, 3, H, W) [-1,1]; act_ids: (1,5) long
    g = torch.Generator(device="cpu").manual_seed(seed)
    hist = hist.to(dev)
    x = torch.randn(1, 3, PAD_H, 48, generator=g).to(dev) * 5.0
    ss = sigma_schedule(steps, dev)
    for i in range(steps):
        sig = ss[i].expand(1)
        s = sigma_data
        c_skip = (s ** 2 / (sig ** 2 + s ** 2)).view(-1, 1, 1, 1)
        c_out = (sig * s / torch.sqrt(sig ** 2 + s ** 2)).view(-1, 1, 1, 1)
        c_in = (1.0 / torch.sqrt(sig ** 2 + s ** 2)).view(-1, 1, 1, 1)
        xin = torch.cat([hist.reshape(1, 12, PAD_H, 48).to(dev), c_in * x], dim=1)
        f = model(xin, sig, act_ids)
        x0 = (c_skip * x + c_out * f).clamp(-1, 1)
        x = x0 + (ss[i + 1] / ss[i]) * (x0 - x)
    return x0


def mask_ids(frames_mask):
    return torch.tensor([frames_mask], dtype=torch.long)


def u8(frames_t):
    return (frames_t.clamp(-1, 1) + 1).mul(127.5).round().to(torch.uint8)


def roll(model, hist_u8, mask, steps, n_frames, dev, seed=7919):
    hist = to_model(hist_u8).to(dev)  # (1,4,3,H,W)
    outs = []
    act = torch.tensor([[mask] * 5], dtype=torch.long, device=dev)
    for i in range(n_frames):
        x = sample_frame(model, hist, act, steps, dev, seed=seed + i)
        fr = ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
        fr = fr.permute(0, 2, 3, 1)[0].cpu().numpy()
        outs.append(fr[:36])  # crop pad
        h = hist[0, 1:]
        h = torch.cat([h, x.clamp(-1, 1).to(torch.float32)[0][None]], dim=0)[-4:]
        hist = pad_t(h)[None].clamp(-1, 1).to(dev)
    return np.stack(outs)


def bg_shift(frames):
    gs = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) for f in frames]
    sdx = sdy = 0.0
    for a, b in zip(gs[:-1], gs[1:]):
        (dx, dy), _ = cv2.phaseCorrelate(a, b)
        sdx += dx
        sdy += dy
    return sdx, sdy


def tux_template(last):
    g = cv2.cvtColor(last, cv2.COLOR_RGB2GRAY)
    h, w = g.shape
    best = None
    for y in range(h // 3, h - 10):
        for x in range(4, w - 10):
            p = g[y:y + 10, x:x + 10]
            dark = float((p < 60).mean())
            if dark > 0:
                s = dark * 10 + float(p.mean())
                if best is None or s > best[0]:
                    best = (s, x, y)
    if best is None:
        return None
    _, x, y = best
    return g[y:y + 10, x:x + 10].copy()


def track(tpl, frames):
    xs = []
    for f in frames:
        g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32)
        res = cv2.matchTemplate(g[9:], tpl.astype(np.float32), cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        xs.append((loc[0] + 5.0, mx))
    good = [x for x, s in xs if s > 0.35]
    return (good[-1] - good[0]) if len(good) >= 3 else None


def bench(args, dev):
    model = EDMUNet(resolution=(PAD_H, 48), context=4).to(dev).eval()
    hist = torch.zeros(1, 4, 3, PAD_H, 48, device=dev)
    act = torch.zeros(1, 5, dtype=torch.long, device=dev)
    x = torch.randn(1, 3, PAD_H, 48, device=dev)
    ss = sigma_schedule(3, dev)
    for steps in (2, 3):
        # warmup
        for _ in range(5):
            sample_frame(model, hist, act, steps, dev)
        torch.cuda.synchronize()
        ts = []
        for _ in range(100 if not args.quick else 20):
            t = time.time()
            sample_frame(model, hist, act, steps, dev)
            torch.cuda.synchronize()
            ts.append((time.time() - t) * 1000)
        ts = np.asarray(ts)
        print("steps=%d: p50 %.1f ms p95 %.1f ms p99 %.1f ms (miss>50ms %.0f%%)"
              % (steps, np.percentile(ts, 50), np.percentile(ts, 95),
                 np.percentile(ts, 99), 100.0 * np.mean(ts > 50)))


def probe(args, dev):
    z = np.load(args.bank, allow_pickle=True)
    groups = np.asarray(z["audit_group"]) if "audit_group" in z.files else np.arange(len(z["ctx"]))
    uniq = sorted(set(int(g) for g in groups))
    hold = set(uniq[-max(1, len(uniq) // 5):])
    idx = [i for i in range(len(z["ctx"])) if int(groups[i]) in hold][:args.nctx]
    if not idx:
        idx = list(range(min(args.nctx, len(z["ctx"]))))
    model = load_model(args.ckpt, dev)
    print("contexts", idx)
    res = {}
    for steps in (3, 2):
        per = {a: [] for a in M}
        for ctx_i, i in enumerate(idx):
            hist = z["ctx"][i][-4:]
            tpl = tux_template(hist[-1])
            for a, m in M.items():
                fr = roll(model, hist, m, steps, args.frames, dev, seed=7919)
                dx, dy = bg_shift(list(fr))
                tdx = track(tpl, fr) if tpl is not None else None
                per[a].append({"bg": float(dx), "tux": tdx})
                if ctx_i < args.video_contexts:
                    os.makedirs(args.videos, exist_ok=True)
                    vp = os.path.join(args.videos, "edm_%s_%dstep_ctx%d.mp4" % (a, steps, i))
                    vw = cv2.VideoWriter(vp, cv2.VideoWriter_fourcc(*"mp4v"), 20,
                                         (fr.shape[2] * 4, fr.shape[1] * 4))
                    for f in fr:
                        vw.write(cv2.cvtColor(cv2.resize(f, None, fx=4, fy=4,
                                                         interpolation=cv2.INTER_NEAREST),
                                              cv2.COLOR_RGB2BGR))
                    vw.release()
                    # also expose a copy in the run dir so the dashboard lists it
                    try:
                        import shutil
                        run_dir = os.path.dirname(args.ckpt)
                        if os.path.isdir(run_dir):
                            shutil.copy(vp, os.path.join(run_dir, os.path.basename(vp)))
                    except Exception:
                        pass
        res[steps] = per
        print("=== steps", steps)
        for a in M:
            bgs = [p["bg"] for p in per[a]]
            bg = np.median(bgs)
            tux = [p["tux"] for p in per[a] if p["tux"] is not None]
            print("  %-5s bg_dx median %+.2f px | per-context %s | tux_dx median %s (n=%d)"
                  % (a, bg, [round(float(x), 1) for x in bgs],
                     ("%+.2f" % float(np.median(tux))) if tux else "None", len(tux)))
        if per["left"] and per["right"] and per["noop"]:
            l = np.median([p["bg"] for p in per["left"]])
            r = np.median([p["bg"] for p in per["right"]])
            n = np.median([p["bg"] for p in per["noop"]])
            print("  bg LR contrast (right-left) %+.2f px, L-N %+.2f, R-N %+.2f"
                  % (r - l, l - n, r - n))
    # one-step PSNR on frozen render manifest
    man = json.load(open(args.clips))
    psnrs = []
    for clip in man["clips"][:12]:
        fr = np.load(clip["file"], mmap_mode="r")
        s = int(clip["start"])
        h4 = np.asarray(fr[s:s + 4])
        gt = np.asarray(fr[s + 4])
        act = int(np.load(clip["file"].replace("/shards/", "/actions/"))[s + 3]) & 63
        hist = to_model(h4)
        x = sample_frame(model, hist, torch.tensor([[act] * 5], device=dev), 3, dev, seed=7919)
        pred = x.clamp(-1, 1).permute(0, 2, 3, 1)[0, :36].cpu().numpy()
        g = gt / 127.5 - 1
        mse = float(np.mean((pred - g) ** 2))
        psnrs.append(10 * math.log10(4.0 / max(mse, 1e-12)))
    print("one-step PSNR (3 steps, 12 clips): %.2f dB" % float(np.mean(psnrs)))
    json.dump({str(k): {a: v for a, v in d.items()} for k, d in res.items()},
              open(args.out, "w"), indent=1)
    print("wrote", args.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["bench", "probe"], required=True)
    ap.add_argument("--ckpt", default="data/ckpt/edm_unet_pilot/final.pt")
    ap.add_argument("--bank", default="data/engine_bank/l1_branch_bank_v10_distinct.npz")
    ap.add_argument("--clips", default="reports/clips_short_12.json")
    ap.add_argument("--out", default="reports/edm_probe.json")
    ap.add_argument("--nctx", type=int, default=8)
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--videos", default="reports/edm")
    ap.add_argument("--video-contexts", type=int, default=2)
    args = ap.parse_args()
    dev = torch.device("cuda")
    if args.mode == "bench":
        bench(args, dev)
    else:
        probe(args, dev)


if __name__ == "__main__":
    main()
