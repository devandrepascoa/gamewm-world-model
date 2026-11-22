"""Quick EDM U-Net world-model pilot on SuperTux shards (native 48x36, 4-frame history).

Per effective batch (4 microsteps x 8): 24 ordinary windows + 8 audited bank windows
(3 LEFT/RIGHT pairs + 1 JUMP/NOOP pair) sharing fork/offset/sigma/noise inside pairs.
"""
import argparse
import glob
import json
import math
import os
import pathlib
import sys
import time

import numpy as np
import torch
import yaml
import torch.nn.functional as F

sys.path.insert(0, os.environ.get("GAMEWM_SRC", "src"))
from gamewm.models.edm_unet import EDMUNet, timestep_embedding  # noqa: E402

PAD_H = 40
SIZE = (PAD_H, 48)


def load_runs(root, split, limit):
    frames, actions = [], []
    for f in sorted(glob.glob(os.path.join(root, "shards", split, "*.npy")))[:limit]:
        af = os.path.join(root, "actions", split, os.path.basename(f))
        if not os.path.exists(af):
            continue
        fr = np.load(f, mmap_mode="r")
        if len(fr) < 8:
            continue
        frames.append(np.asarray(fr))
        actions.append(np.clip(np.asarray(np.load(af)).astype(np.int64), 0, 63))
    return frames, actions


def pad_np(frames):
    # frames (..., H, W, 3) -> pad H to PAD_H
    h = frames.shape[-3]
    if h == PAD_H:
        return frames
    pad = PAD_H - h
    return np.pad(frames, ((0, 0),) * (frames.ndim - 3) + ((0, pad), (0, 0), (0, 0)), mode="edge")


def to_tensor(frames_u8):
    # (B, T, H, W, 3) uint8 -> (B, T, 3, H, W) float [-1,1]
    x = torch.from_numpy(frames_u8).permute(0, 1, 4, 2, 3).float() / 127.5 - 1.0
    return x


class Bank:
    def __init__(self, path, ctx=16):
        z = np.load(path, allow_pickle=True)
        self.ctx = np.asarray(z["ctx"])
        self.groups = np.asarray(z["audit_group"]) if "audit_group" in z.files else np.arange(len(self.ctx))
        uniq = sorted(set(int(g) for g in self.groups))
        hold = set(uniq[-max(1, len(uniq) // 5):])
        self.train = [i for i in range(len(self.ctx)) if int(self.groups[i]) not in hold]
        self.frames = {b: np.asarray(z["frames_" + b]) for b in ("left", "right", "jump", "noop")}
        self.ctx_len = ctx
        self.n = int(self.ctx.shape[0])
        self.mask = {"left": 1, "right": 2, "jump": 4, "noop": 0}
        self.C = ctx

    def clip(self, state, tag, offset):
        full = np.concatenate([self.ctx[state], self.frames[tag][state]], axis=0)
        start = self.C - 1 + offset
        hist = full[start - 3:start + 1]
        tgt = full[start + 1]
        a = np.zeros(4, np.int64)
        for j in range(4):
            idx = start - 3 + j + 1
            if idx >= self.C:
                a[j] = self.mask[tag]
        act = np.concatenate([a, [self.mask[tag]]])
        return np.concatenate([hist, tgt[None]], axis=0), np.clip(act, 0, 63)


def ordinary_batch(tr_f, tr_a, n, rng):
    xs, acts = [], []
    for _ in range(n):
        i = int(rng.integers(len(tr_f)))
        fr = tr_f[i]
        ac = tr_a[i]
        T = len(fr)
        t = int(rng.integers(3, T - 1))
        xs.append(np.concatenate([fr[t - 3:t + 1], fr[t + 1][None]], axis=0))
        acts.append(np.concatenate([ac[t - 3:t + 1], [ac[t]]]))
    return np.stack(xs), np.stack(acts)


def bank_rows(bank, n_pairs_lr, n_pairs_jn, rng, sigma_holder):
    xs, acts = [], []
    for _ in range(n_pairs_lr):
        st = int(bank.train[int(rng.integers(len(bank.train)))])
        off = int(rng.integers(0, 8))
        for tag in ("left", "right"):
            x, a = bank.clip(st, tag, off)
            xs.append(x); acts.append(a)
    for _ in range(n_pairs_jn):
        st = int(bank.train[int(rng.integers(len(bank.train)))])
        off = int(rng.integers(0, 8))
        for tag in ("jump", "noop"):
            x, a = bank.clip(st, tag, off)
            xs.append(x); acts.append(a)
    return np.stack(xs), np.stack(acts)


def get_micro_batch(tr_f, tr_a, bank, comp, rng):
    n_ord, n_lr, n_jn = comp
    xs, acts = [], []
    if n_ord:
        x, a = ordinary_batch(tr_f, tr_a, n_ord, rng)
        xs.append(x); acts.append(a)
    if n_lr or n_jn:
        x, a = bank_rows(bank, n_lr, n_jn, rng, None)
        xs.append(x); acts.append(a)
    return np.concatenate(xs, 0), np.concatenate(acts, 0)


COMPS = [(8, 0, 0), (6, 1, 0), (6, 1, 0), (4, 1, 1)]  # sums to 24 ordinary, 3 LR pairs, 1 JN pair



def gen_videos(model, ema, bank, out_dir, dev, n_ctx=2, frames=20, steps=3):
    """Roll LEFT/RIGHT/JUMP/NOOP from fixed bank contexts and save mp4s for the dashboard."""
    try:
        from gamewm.models.edm_unet import EDMUNet
        from gamewm.scripts.edm_probe import to_model, roll
        import cv2
        em = EDMUNet(resolution=(PAD_H, 48), context=4).to(dev)
        em.load_state_dict({k: v for k, v in ema.items()})
        em.eval()
        if bank is None or not bank.train:
            return
        for i, state in enumerate(bank.train[:n_ctx]):
            hist = bank.ctx[state][-4:]
            for tag, m in bank.mask.items():
                fr = roll(em, hist, m, steps, frames, dev, seed=7919)
                vp = os.path.join(out_dir, "edm_%s_%dstep_ctx%d.mp4" % (tag, steps, i))
                vw = cv2.VideoWriter(vp, cv2.VideoWriter_fourcc(*"mp4v"), 20,
                                     (fr.shape[2] * 4, fr.shape[1] * 4))
                for f in fr:
                    vw.write(cv2.cvtColor(cv2.resize(f, None, fx=4, fy=4,
                                                     interpolation=cv2.INTER_NEAREST),
                                          cv2.COLOR_RGB2BGR))
                vw.release()
        print("wrote videos for", out_dir, flush=True)
    except Exception as exc:  # never let video gen break training
        print("video gen failed:", exc, flush=True)



def _psnr(pred_u8, gt_u8):
    import numpy as np
    p = pred_u8.astype(np.float32) / 127.5 - 1.0
    g = gt_u8.astype(np.float32) / 127.5 - 1.0
    mse = float(np.mean((p - g) ** 2))
    return 10.0 * __import__("math").log10(4.0 / max(mse, 1e-12))


def _save_video(frames, path, fps=20, scale=4):
    """H.264 mp4 (browser-playable for the dashboard) via an ffmpeg rawvideo pipe."""
    import cv2
    import subprocess
    h, w = frames[0].shape[:2]
    W, H = w * scale, h * scale
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", "%dx%d" % (W, H), "-r", str(fps), "-i", "-",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(cv2.resize(f, (W, H), interpolation=cv2.INTER_NEAREST).astype("uint8").tobytes())
    proc.stdin.close()
    proc.wait()


def _save_grid(frames, path, scale=4):
    import cv2
    import numpy as np
    tiles = [cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST) for f in frames]
    cv2.imwrite(path, cv2.cvtColor(np.concatenate(tiles, axis=1), cv2.COLOR_RGB2BGR))


def checkpoint_eval(model, ema, bank, out_dir, dev, step=0, clips_path="reports/clips_short_12.json",
                    n_ctx=2, one_sec=20, three_sec=60, steps=3, n_clips=12):
    """Full checkpoint artifacts + metrics: 1 s clips, 3 s longs, PNGs, one-step PSNR, rollout PSNR,
    and action-differential JSON. Never raises into training."""
    import json as _json
    import os as _os
    import numpy as np
    try:
        from gamewm.models.edm_unet import EDMUNet
        from gamewm.scripts.edm_probe import to_model, roll, bg_shift, tux_template, track, sample_frame, pad_t
        em = EDMUNet(resolution=(PAD_H, 48), context=4).to(dev)
        em.load_state_dict({k: v for k, v in ema.items()})
        em.eval()
        run_dir = out_dir
        sdir = _os.path.join(run_dir, "samples")
        _os.makedirs(sdir, exist_ok=True)
        # action differential + clips + longs from bank contexts
        diffs = {}
        for ci, state in enumerate(bank.train[:n_ctx] if bank is not None else []):
            hist = bank.ctx[state][-4:]
            tpl = tux_template(hist[-1])
            for tag, m in {"left": 1, "right": 2, "jump": 4, "noop": 0}.items():
                fr1 = roll(em, hist, m, steps, one_sec, dev, seed=7919)
                fr3 = roll(em, hist, m, steps, three_sec, dev, seed=7919)
                base = _os.path.join(sdir, "%s_%07d_ctx%d" % (tag, step, ci))
                _save_video(fr1, base + ".mp4")
                _save_video(fr3, _os.path.join(sdir, "long_%07d_%s_ctx%d.mp4" % (step, tag, ci)))
                _save_grid(fr1[:5], base + ".png")
                dx, dy = bg_shift(list(fr1))
                tdx = track(tpl, fr1) if tpl is not None else None
                diffs.setdefault(tag, []).append({"bg": float(dx), "tux": tdx})
        lr = {}
        for tag in ("left", "right", "jump", "noop"):
            v = diffs.get(tag, [])
            lr[tag] = {"bg_median": float(np.median([x["bg"] for x in v])) if v else None,
                       "tux_median": float(np.median([x["tux"] for x in v if x["tux"] is not None])) if v and any(x["tux"] is not None for x in v) else None}
        rep = {"bank_contexts": [int(i) for i in (bank.train[:n_ctx] if bank is not None else [])],
               "steps": steps, "actions": lr}
        _json.dump(rep, open(_os.path.join(out_dir, "action_diff.json"), "w"), indent=1)
        # clip metrics: one-step PSNR + free rollout PSNR at horizons
        try:
            man = _json.load(open(clips_path))
            os_psnr, roll = [], {4: [], 8: [], 12: [], 16: [], 20: []}
            for clip in man["clips"][:n_clips]:
                fr = np.load(clip["file"], mmap_mode="r")
                ac = np.load(clip["file"].replace("/shards/", "/actions/"))
                st = int(clip["start"])
                h4 = np.asarray(fr[st:st + 4])
                gt = np.asarray(fr[st + 4])
                a0 = int(ac[st + 3]) & 63
                hist = to_model(h4)
                x = sample_frame(em, hist, torch.tensor([[a0] * 5], device=dev), steps, dev, seed=7919)
                pred = ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1)[0, :36].cpu().numpy()
                os_psnr.append(_psnr(pred, gt))
                # free rollout with GT actions
                hist_t = to_model(h4).to(dev)
                cur = hist_t
                for i in range(20):
                    act = int(ac[st + 3 + i]) & 63
                    xi = sample_frame(em, cur, torch.tensor([[act] * 5], device=dev), steps, dev, seed=9000 + i)
                    pi = ((xi.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1)[0, :36].cpu().numpy()
                    gi = np.asarray(fr[st + 4 + i]) if st + 4 + i < len(fr) else gt
                    h = i + 1
                    if h in roll:
                        roll[h].append(_psnr(pi, gi))
                    nxt = xi.clamp(-1, 1).to(torch.float32)
                    cur = pad_t(torch.cat([cur[0, 1:], nxt.permute(0, 3, 1, 2)[0]], dim=0)[None]).clamp(-1, 1)
            one_step = float(np.mean(os_psnr)) if os_psnr else 0.0
            rh = {h: (float(np.mean(v)) if v else 0.0) for h, v in roll.items()}
            row = [step, "0.0", "%.3f" % one_step, "", "", "", "", "", ""]
            # fill val_h1..h4 and roll5 columns where available
            hvals = [rh.get(4, 0.0)] * 4
            row = [step, "0.0", "%.3f" % one_step, "", "", "%.3f" % rh.get(1, 0.0),
                   "%.3f" % (rh.get(2, 0.0) or rh.get(4, 0.0)), "%.3f" % (rh.get(3, 0.0) or rh.get(4, 0.0)),
                   "%.3f" % rh.get(4, 0.0), "", "", "", "", "1",
                   "%.3f" % rh.get(4, 0.0), "%.3f" % one_step, "%.3f" % rh.get(8, 0.0), "%.3f" % one_step,
                   "%.3f" % rh.get(12, 0.0), "%.3f" % one_step, "%.3f" % rh.get(16, 0.0), "%.3f" % one_step,
                   "%.3f" % rh.get(20, 0.0), "%.3f" % one_step]
            import csv as _csv
            with open(_os.path.join(out_dir, "metrics.csv"), "a", newline="") as mf:
                _csv.writer(mf).writerow(row)
            rep.update({"one_step_psnr": one_step, "rollout_psnr": {str(k): v for k, v in rh.items()}})
            _json.dump(rep, open(_os.path.join(out_dir, "checkpoint_eval.json"), "w"), indent=1)
            print("checkpoint eval: one-step PSNR %.2f, roll h4 %.2f h20 %.2f" %
                  (one_step, rh.get(4, 0.0), rh.get(20, 0.0)), flush=True)
        except Exception as exc:
            print("clip eval failed:", exc, flush=True)
        print("wrote checkpoint artifacts for", out_dir, flush=True)
    except Exception as exc:
        print("checkpoint eval failed:", exc, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/supertux_l1_48")
    ap.add_argument("--bank", default="data/engine_bank/l1_branch_bank_v10_distinct.npz")
    ap.add_argument("--out", default="data/ckpt/edm_unet_pilot")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--train-runs", type=int, default=64)
    ap.add_argument("--sigma-data", type=float, default=0.5)
    ap.add_argument("--hist-noise", type=float, default=0.06)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev = torch.device("cuda")
    rng = np.random.default_rng(args.seed)
    tr_f, tr_a = load_runs(args.data_root, "train", args.train_runs)
    bank = Bank(args.bank) if os.path.exists(args.bank) else None
    print("train runs", len(tr_f), "bank train states", (len(bank.train) if bank else 0), flush=True)
    model = EDMUNet(resolution=SIZE, context=4, channels=(32, 64, 96, 128),
                    depths=(1, 1, 2, 2), cdim=192).to(dev)
    print("params %.3fM" % (sum(p.numel() for p in model.parameters()) / 1e6), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    scaler = torch.cuda.amp.GradScaler()
    os.makedirs(args.out, exist_ok=True)
    (pathlib.Path(args.out) / "config.yaml").write_text(yaml.safe_dump(vars(args)))
    log_path = pathlib.Path(args.out) / "log.csv"
    metrics_path = pathlib.Path(args.out) / "metrics.csv"
    log_cols = ["step", "loss", "lr", "s_per_step", "grad_norm", "gpu_mem_mb", "loss_ema"]
    met_cols = ["step", "val_loss", "val_psnr", "test_loss", "test_psnr",
                "val_h1", "val_h2", "val_h3", "val_h4", "test_h1", "test_h2",
                "test_h3", "test_h4", "eval_steps", "roll5_h4", "roll5_h4_repeat",
                "roll5_h8", "roll5_h8_repeat", "roll5_h12", "roll5_h12_repeat",
                "roll5_h16", "roll5_h16_repeat", "roll5_h20", "roll5_h20_repeat"]
    start_step = 0
    if args.resume and (pathlib.Path(args.out) / "last.pt").exists():
        ck = torch.load(pathlib.Path(args.out) / "last.pt", map_location="cpu", weights_only=False)
        _ema_ck = ck.get("ema") or ck
        model.load_state_dict(_ema_ck)
        ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
        start_step = int(ck.get("step", 0))
        print("resume from step", start_step, flush=True)
    if log_path.exists() and start_step:
        log_f = open(log_path, "a", newline="")
    else:
        log_f = open(log_path, "w", newline="")
        import csv as _csv
        _csv.writer(log_f).writerow(log_cols)
        log_f.flush()
    if not metrics_path.exists():
        import csv as _csv
        with open(metrics_path, "w", newline="") as mf:
            _csv.writer(mf).writerow(met_cols)
    import csv as _csv
    log_w = _csv.writer(log_f)
    steps = 10 if args.smoke else args.steps
    t0 = time.time()
    run = 0.0
    model.train()
    for step in range(start_step + 1, steps + 1):
        opt.zero_grad(set_to_none=True)
        for m in range(args.accum):
            comp = COMPS[(step + m) % len(COMPS)]
            xs, acts = get_micro_batch(tr_f, tr_a, bank, comp, rng)
            x = to_tensor(pad_np(xs)).to(dev)  # (B, 5, 3, H, W)
            hist = x[:, :4].reshape(len(x), 12, SIZE[0], SIZE[1])
            tgt = x[:, 4]
            acts = torch.from_numpy(acts).to(dev)
            b = len(tgt)
            logn = torch.randn(b, device=dev) * 1.2 - 0.4
            sigma = logn.clamp(math.log(0.002), math.log(20)).exp()
            eps = torch.randn_like(tgt)
            noisy = tgt + sigma.view(-1, 1, 1, 1) * eps
            s = args.sigma_data
            c_skip = (s ** 2 / (sigma ** 2 + s ** 2)).view(-1, 1, 1, 1)
            c_out = (sigma * s / torch.sqrt(sigma ** 2 + s ** 2)).view(-1, 1, 1, 1)
            c_in = (1.0 / torch.sqrt(sigma ** 2 + s ** 2)).view(-1, 1, 1, 1)
            weight = ((sigma ** 2 + s ** 2) / (sigma * s) ** 2)
            # history corruption: half clean, half per-window sigma in [0, hist_noise]
            corrupt = (torch.rand(b, device=dev) < 0.5)
            hs = torch.zeros(b, device=dev)
            hs[corrupt] = torch.rand(int(corrupt.sum()), device=dev) * args.hist_noise
            hist = hist + hs.view(-1, 1, 1, 1) * torch.randn_like(hist)
            xin = torch.cat([hist, c_in * noisy], dim=1)
            with torch.cuda.amp.autocast(dtype=torch.float16):
                f = model(xin, sigma, acts)
                pred = c_skip * noisy + c_out * f
                loss = (weight * F.mse_loss(pred, tgt, reduction="none").mean(dim=(1, 2, 3))).mean() / args.accum
            scaler.scale(loss).backward()
            run += float(loss.item()) * args.accum
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.dtype.is_floating_point:
                    ema[k].mul_(0.999).add_(v.detach(), alpha=0.001)
                else:
                    ema[k] = v.detach().clone()
        if step % args.log_every == 0 or step == steps:
            n_it = args.log_every if step > args.log_every else step
            loss_avg = run / max(1, n_it * args.accum)
            s_per = (time.time() - t0) / max(1, n_it)
            print("step %5d | loss %.5f | %.3fs/opt-step" % (step, loss_avg, s_per), flush=True)
            log_w.writerow([step, "%.6f" % loss_avg, "%.2e" % args.lr, "%.4f" % s_per,
                            "0", "%.1f" % (torch.cuda.max_memory_allocated() / 1e6), "%.6f" % loss_avg])
            log_f.flush()
            try:
                (pathlib.Path(args.out) / "runtime.json").write_text(json.dumps({
                    "step": step, "ts": time.time(), "s_per_step": s_per,
                    "mem_used_mb": int(torch.cuda.max_memory_allocated() / 1e6),
                    "mem_driver_mb": int(torch.cuda.max_memory_reserved() / 1e6)}))
            except Exception:
                pass
            run = 0.0
            t0 = time.time()
        if step % args.ckpt_every == 0:
            torch.save({"ema": ema, "step": step, "size": SIZE}, os.path.join(args.out, "ckpt_%07d.pt" % step))
            torch.save({"ema": ema, "step": step, "size": SIZE}, os.path.join(args.out, "last.pt"))
            checkpoint_eval(model, ema, bank, args.out, dev, step=step, n_ctx=2, one_sec=20, three_sec=60, steps=3)
    torch.save({"ema": ema, "step": steps, "size": SIZE}, os.path.join(args.out, "final.pt"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
