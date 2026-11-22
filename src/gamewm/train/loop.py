"""Training loop for the next-chunk flow-matching world model."""

import csv
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from gamewm.data.action_bank import ActionBankDataset
from gamewm.data.dataset import WindowDataset, WeightedWindowSampler
from gamewm.diffusion.flow import (action_bits, corrupt, rollout, sample_chunk,
                                    target_actions)
from gamewm.models.dit import DiT
from gamewm.platform import describe, get_device, require_accelerator


def _git(repo, *args, timeout=60):
    return subprocess.run(["git", "-C", str(repo)] + list(args),
                          capture_output=True, text=True, timeout=timeout)


def _auto_commit_init(cfg):
    """Prepare an experiment branch for automatic result commits (macOS only)."""
    if sys.platform != "darwin" and os.environ.get("GAMEWM_AUTOCOMMIT_TEST") != "1":
        print("auto-commit is macOS-only; disabled on this platform")
        return {}
    try:
        repo = Path(__file__).resolve().parents[3]
        if _git(repo, "rev-parse", "--git-dir").returncode != 0:
            print("auto-commit disabled: not a git repository")
            return {}
        branch = _git(repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
        if not branch.startswith("m5/"):
            base = "m5/" + time.strftime("%Y%m%d")
            want = base
            n = 1
            while _git(repo, "rev-parse", "--verify", want).returncode == 0:
                n += 1
                want = f"{base}-{n}"
            r = _git(repo, "checkout", "-b", want)
            if r.returncode != 0:
                print(f"auto-commit disabled: cannot create {want}: {r.stderr.strip()[:200]}")
                return {}
            branch = want
        elif not branch.startswith("m5/"):
            print(f"auto-commit disabled: current branch {branch} is not an m5/* experiment branch")
            return {}
        sha = _git(repo, "rev-parse", "HEAD").stdout.strip()
        push = bool(cfg["train"].get("auto_commit_push", False))
        push_every = bool(cfg["train"].get("auto_commit_push_every", False))
        print(f"auto-commit enabled on {branch} (source {sha[:8]}, "
              f"push_at_end={push}, push_every={push_every})")
        return {"branch": branch, "source_sha": sha, "push": push,
                "push_every": push_every, "last_step": None}
    except Exception as exc:
        print(f"auto-commit disabled: {exc}")
        return {}


def _auto_commit_results(out, cfg, step, state, final=False):
    """Commit only this run's allowlisted artifacts; never raises into training."""
    if not state:
        return
    try:
        if state.get("last_step") == step and not final:
            return
        if final and state.get("final_done"):
            return
        repo = Path(__file__).resolve().parents[3]
        branch_now = _git(repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
        if branch_now != state.get("branch"):
            print(f"auto-commit skipped: branch changed to {branch_now} "
                  f"(expected {state.get('branch')})")
            return
        out = Path(out)
        run = out.name
        res = repo / "results" / run
        res.mkdir(parents=True, exist_ok=True)
        for name in ("metrics.csv", "log.csv", "config.yaml", "runtime.json"):
            src = out / name
            if src.exists():
                shutil.copy2(src, res / name)
        (res / "source_sha.txt").write_text(state["source_sha"] + "\n")
        (res / "env.txt").write_text(
            f"python {sys.version.split()[0]}\ntorch {torch.__version__}\n")
        (res / "checkpoint_step.txt").write_text(f"step {step}\n")
        artifacts = ("metrics.csv", "log.csv", "config.yaml", "runtime.json",
                     "source_sha.txt", "env.txt", "checkpoint_step.txt")
        paths = [f"results/{run}/{name}" for name in artifacts if (res / name).exists()]
        if final:
            tag = run.replace("l1_", "")
            report_names = (
                f"quality_{tag}.json", f"quality_{tag}.md",
                f"engine_{tag}.json", f"engine_{tag}.md",
                f"rollout_{tag}_val15.json", f"rollout_{tag}_10s.json",
                f"rollout_{tag}_30s.json",
            )
            for name in report_names:
                if (repo / "reports" / name).is_file():
                    paths.append(f"reports/{name}")
        add_rc = 0
        for path in paths:
            r = _git(repo, "add", "--", path)
            add_rc = add_rc or r.returncode
        if add_rc != 0:
            print(f"auto-commit skipped ({run} step {step}): git add failed")
            return
        r = _git(repo, "commit", "--only", "-m",
                 f"auto: {run} step {step}", "--", *paths, timeout=180)
        if r.returncode != 0:
            print(f"auto-commit skipped ({run} step {step}): {r.stderr.strip()[:200]}")
            return
        if final:
            state["final_done"] = True
        else:
            state["last_step"] = step
        status = "committed locally"
        want_push = bool(state.get("push")) and (final or bool(state.get("push_every")))
        if want_push:
            pushed_ok = False
            try:
                P = _git(repo, "push", "-u", "origin", state["branch"], timeout=240)
                pushed_ok = P.returncode == 0
            except subprocess.TimeoutExpired:
                pushed_ok = False
            if pushed_ok:
                if final:
                    state["pushed"] = True
                status = "committed + pushed"
            else:
                status = "committed locally, push pending"
        print(f"auto-commit: {run} step {step} {status} on {state['branch']}")
    except Exception as exc:
        print(f"auto-commit skipped: {exc}")


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if s.dtype.is_floating_point:
                s.mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)
            else:
                s.copy_(v)

    def state_dict(self):
        return {k: v.detach().cpu() for k, v in self.shadow.items()}


def _motion_loss(pred, target):
    """Temporal-difference (motion) loss: encourages actual frame-to-frame change.

    A static (mean-collapse) prediction has zero temporal difference, which pixel
    MSE tolerates when motion is small; this term penalizes that directly and keeps
    the direction because the difference is signed.
    """
    if pred.shape[2] < 2:
        return pred.new_zeros(())
    return torch.nn.functional.mse_loss(pred[:, :, 1:] - pred[:, :, :-1],
                                        target[:, :, 1:] - target[:, :, :-1])


def lr_at(step, base_lr, warmup, total):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))


def build_model(cfg):
    return DiT(
        res=cfg["model"]["res"],
        context=cfg["data"]["context"],
        target=cfg["data"]["target"],
        patch=tuple(cfg["model"]["patch"]),
        dim=cfg["model"]["dim"],
        depth=cfg["model"]["depth"],
        heads=cfg["model"]["heads"],
        in_ch=cfg["model"].get("in_ch", 3),
        action_embed=cfg["model"].get("action_embed", False),
        post_conv=cfg["model"].get("post_conv", False),
    )


_ACTION_BANK_DS = None


def _should_eval(step, end_step, eval_every):
    """Routine eval every eval_every steps AND always at the final step."""
    return step % max(1, int(eval_every)) == 0 or step >= end_step


def _should_test(step, end_step, test_every):
    """Test split at the final step and, if configured, every test_every steps."""
    if step >= end_step:
        return True
    return int(test_every) > 0 and step % int(test_every) == 0


def _flush_csv_row(ftm, row):
    """Write one CSV row and make it durable (flush + fsync) immediately.

    Any I/O error (flush or fsync) is propagated so the caller aborts BEFORE
    saving/advancing last.pt; a failed sync must never be silently ignored.
    """
    csv.writer(ftm).writerow(row)
    ftm.flush()
    os.fsync(ftm.fileno())


def _ensure_trailing_newline(path):
    """On resume, append ONE newline if the file's last byte is not one.

    Never alters existing bytes: a torn fragment simply becomes its own malformed
    line that readers skip on the next start.
    """
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return False
    with path.open("rb") as fh:
        fh.seek(-1, os.SEEK_END)
        last = fh.read(1)
    if last == b"\n":
        return False
    with path.open("ab") as fh:
        fh.write(b"\n")
        fh.flush()
        os.fsync(fh.fileno())
    return True


def _open_csv(path, cols, resume):
    """Simple append/write CSV open: no reading, rotation, truncation or filtering.

    - non-resume: truncate (fresh run) and write the header
    - resume: append; if the existing tail lacks a newline, add exactly one first
    - empty/missing file: write the header
    """
    path = Path(path)
    mode = "a" if resume else "w"
    size = path.stat().st_size if path.exists() else 0
    if mode == "a" and size > 0:
        _ensure_trailing_newline(path)
    fh = open(path, mode, newline="")
    writer = csv.writer(fh)
    if mode == "w" or size == 0:
        writer.writerow(cols)
        fh.flush()
    return fh, writer


def _periodic_test_due(step, end_step, test_every, will_eval):
    """Periodic test evaluations run on test_every multiples even off the eval grid."""
    if step >= end_step or will_eval:
        return False
    return int(test_every) > 0 and step % int(test_every) == 0


def _require_resume_ckpt(resume, ckpt):
    """Raise when --resume was requested but the checkpoint does not exist."""
    if resume and not Path(ckpt).exists():
        raise SystemExit(f"--resume requested but checkpoint is missing: {ckpt}")


def _rotate_checkpoints(recent, keep):
    """Delete the oldest checkpoint files once more than `keep` exist."""
    removed = []
    for _ in range(max(0, len(recent) - keep)):
        old = recent.popleft()
        try:
            if old.exists():
                old.unlink()
                removed.append(old)
        except OSError:
            pass
    return removed


def _rng_isolate(fn, *a, **kw):
    """Run fn without perturbing the global training RNGs."""
    torch_state = torch.get_rng_state()
    np_state = np.random.get_state()
    py_state = random.getstate()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        return fn(*a, **kw)
    finally:
        torch.set_rng_state(torch_state)
        np.random.set_state(np_state)
        random.setstate(py_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


def _rng_state():
    st = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
          "random": random.getstate()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    if _ACTION_BANK_DS is not None:
        st["action_bank"] = _ACTION_BANK_DS.rng.bit_generator.state
    return st


def _save(path, model, ema, opt, scaler, step, cfg):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "ema": ema.state_dict(),
            "opt": opt.state_dict(),
            "scaler": scaler.state_dict() if scaler else None,
            "step": step,
            "cfg": cfg,
                "rng": _rng_state(),
        },
        tmp,
    )
    os.replace(tmp, path)


def _psnr(pred, gt, clamp_mse=1e-3):
    mse = ((pred - gt) ** 2).mean().item()
    return 10.0 * math.log10(4.0 / max(mse, clamp_mse))


def _val_batch(ds, n, dev):
    """Stratified batch: spread windows across runs instead of only the first."""
    idxs = []
    for i in range(len(ds.files)):
        starts = ds.start_of[ds.shard_of == i]
        if len(starts):
            idxs.append((i, int(starts[len(starts) // 2])))
        if len(idxs) >= n:
            break
    xs, acts = [], []
    for i, s in idxs:
        x, a = ds._window(i, s)
        xs.append(x)
        acts.append(a)
    return torch.stack(xs).to(dev), torch.stack(acts).to(dev)


def _build_long_sample(val_ds, cfg, dev, chunks=15):
    """Fixed 16-frame seed + GT actions for a 3 s continuous rollout preview."""
    import numpy as np
    C, T = cfg["data"]["context"], cfg["data"]["target"]
    need = C + chunks * T
    for f in val_ds.files:
        try:
            clip = np.load(f, mmap_mode="r")
            valid = np.load(val_ds.valid_root / f.name) if val_ds.valid_root else None
            act = np.load(val_ds.actions_root / f.name) if val_ds.actions_root else None
        except Exception:
            continue
        if len(clip) < need or act is None:
            continue
        starts = range(0, len(clip) - need + 1)
        if valid is not None:
            starts = [s0 for s0 in starts if valid[s0:s0 + need].all()]
        if not starts:
            continue
        s0 = starts[len(starts) // 2]
        seed_u8 = np.ascontiguousarray(clip[s0:s0 + C])
        gt_u8 = np.ascontiguousarray(clip[s0 + C:s0 + need])
        ctx = torch.from_numpy(seed_u8).permute(3, 0, 1, 2).float() / 127.5 - 1
        gt = torch.from_numpy(gt_u8).permute(3, 0, 1, 2).float() / 127.5 - 1
        acts = torch.from_numpy(np.asarray(
            act[s0 + C - 1:s0 + C - 1 + chunks * T]).astype(np.int64))
        return (ctx.unsqueeze(0).to(dev), gt.unsqueeze(0).to(dev),
                acts.unsqueeze(0).to(dev), seed_u8, gt_u8)
    return None


def _save_long_rollout(model, sample, cfg, out, step, dev, chunks=15):
    """3 s free-running rollout from the 16-frame seed; seed|generated boundary."""
    import time as _t
    t0 = _t.time()
    ctx, gt, acts, seed_u8, gt_u8 = sample
    T = cfg["data"]["target"]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16,
                                         enabled=dev.type == "cuda"):
        frames = rollout(model, ctx, chunks=chunks,
                         steps=cfg["train"].get("eval_steps", 1), actions=acts)
    pred = frames[:, :, ctx.shape[2]:].float()[0].permute(1, 0, 2, 3).cpu()
    # reuse the evaluator preview writer (seed | generated, progressive reveal)
    try:
        import numpy as np
        from gamewm.scripts.rollout_eval import write_preview
        full_clip = np.concatenate([seed_u8, gt_u8], axis=0)
        d = Path(out) / "samples"
        d.mkdir(parents=True, exist_ok=True)
        write_preview(full_clip, pred, d / f"long_{step:07d}.mp4", ctx.shape[2])
    except Exception as e:
        print(f"  long rollout preview failed: {e}")
    return _t.time() - t0


def _build_roll5_clips(val_ds, cfg, dev, chunks=5, n=16):
    return _build_sample_clips(val_ds, cfg, dev, chunks=chunks, n=n)


def _evaluate_roll5(model, clips, cfg, dev, chunks=5, steps=1):
    """5-chunk free-running rollout on a fixed subset.

    Uses a fixed deterministic noise sequence per clip/chunk so checkpoint
    comparisons are paired; scores the named frames h4,h8,...,h20 (single
    frame each, not pooled bands) against the repeat-last baseline.
    """
    import numpy as np
    T = cfg["data"]["target"]
    n = chunks * T
    hs = [4, 8, 12, 16, 20]
    err = {h: [0.0, 0.0] for h in hs}  # [free, repeat]
    count = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16,
                                         enabled=dev.type == "cuda"):
        for ci, (ctx, gt, acts) in enumerate(clips):
            cur = ctx
            parts = []
            for k in range(chunks):
                g = torch.Generator(device="cpu").manual_seed(10091 + ci * 100 + k)
                eps = torch.randn(1, 3, T, ctx.shape[-2], ctx.shape[-1],
                                  generator=g).to(dev)
                a = acts[:, k * T:(k + 1) * T].to(dev)
                p = sample_chunk(model, cur, steps=steps, actions=a, eps=eps)
                parts.append(p.float())
                cur = torch.cat([cur[:, :, p.shape[2]:], p.detach().to(cur.dtype)], dim=2)
            pred = torch.cat(parts, dim=2)[0].permute(1, 0, 2, 3)
            g = gt[0].permute(1, 0, 2, 3)
            rep = ctx[:, :, -1:].expand(-1, -1, n, -1, -1)[0].permute(1, 0, 2, 3)
            for h in hs:
                err[h][0] += float(((pred[h - 1] - g[h - 1]) ** 2).mean())
                err[h][1] += float(((rep[h - 1] - g[h - 1]) ** 2).mean())
            count += 1
    out = {}
    if not count:
        return out
    for h in hs:
        out[f"roll5_h{h}"] = _psnr_mse(err[h][0] / count)
        out[f"roll5_h{h}_repeat"] = _psnr_mse(err[h][1] / count)
    return out


def _psnr_mse(mse):
    import math
    return 10.0 * math.log10(4.0 / max(mse, 1e-3))


def _save_sample(model, val_x, val_act, cfg, out, step, dev):
    """Save GT vs predicted target-frame grid for the dashboard."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return
    C, T = cfg["data"]["context"], cfg["data"]["target"]
    ctx = val_x[:1, :, :C]
    act = target_actions(val_act[:1], C, T)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16,
                                         enabled=dev.type == "cuda"):
        pred = sample_chunk(model, ctx, steps=cfg["train"].get("eval_steps", 8),
                            actions=act)
    def to_u8(t):
        t = ((t.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
        return t.permute(0, 2, 3, 1).cpu().numpy()[0]
    gt = to_u8(val_x[:1, :, C:C + T])
    pr = to_u8(pred.float())
    row = np.concatenate([gt, pr], axis=2)  # T x H x (2W) x 3
    img = np.repeat(np.repeat(row, 6, axis=1), 6, axis=2)
    d = Path(out) / "samples"
    d.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(d / f"step_{step:07d}.png"),
                cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def _build_sample_clips(val_ds, cfg, dev, chunks=2, n=3):
    """Pick n fixed held-out clips (different runs) for GT-vs-prediction videos."""
    import numpy as np
    C, T = cfg["data"]["context"], cfg["data"]["target"]
    need = C + chunks * T
    clips = []
    for f in val_ds.files:
        try:
            clip = np.load(f, mmap_mode="r")
            valid = np.load(val_ds.valid_root / f.name) if val_ds.valid_root else None
            act = np.load(val_ds.actions_root / f.name) if val_ds.actions_root else None
        except Exception:
            continue
        if len(clip) < need or act is None:
            continue
        starts = range(0, len(clip) - need + 1)
        if valid is not None:
            starts = [s for s in starts if valid[s:s + need].all()]
        if not starts:
            continue
        # middle valid start: more varied motion than the first frames
        s0 = starts[len(starts) // 2]
        ctx = torch.from_numpy(np.asarray(clip[s0:s0 + C])).permute(3, 0, 1, 2).float()
        gt = torch.from_numpy(np.asarray(clip[s0 + C:s0 + need])).permute(3, 0, 1, 2).float()
        # action logged at frame f drives the transition f -> f+1
        acts = torch.from_numpy(np.asarray(
            act[s0 + C - 1:s0 + C - 1 + chunks * T]).astype(np.int64))
        clips.append((ctx.unsqueeze(0).to(dev) / 127.5 - 1.0,
                      gt.unsqueeze(0).to(dev) / 127.5 - 1.0,
                      acts.unsqueeze(0).to(dev)))
        if len(clips) >= n:
            break
    return clips


def _save_sample_video(model, samples, cfg, out, step, dev):
    """Write out/samples/step_XXXXXX.mp4 + per-segment timeline PNGs.

    The video concatenates 3 independent rollout segments (different held-out
    runs); each segment shows one [GT | prediction] frame per generated step,
    looped 3x so the clip is long enough to read.
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        return 0.0
    t0 = time.time()
    T = cfg["data"]["target"]
    chunks = cfg["train"].get("sample_chunks", 2)
    d = Path(out) / "samples"
    d.mkdir(parents=True, exist_ok=True)
    scale = 6
    fgap = np.full((36, 3, 3), 30, np.uint8)
    seg_canvases = []
    rows_all = []
    for k, (ctx, gt, acts) in enumerate(samples):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16,
                                             enabled=dev.type == "cuda"):
            frames = rollout(model, ctx, chunks=chunks,
                             steps=cfg["train"].get("eval_steps", 8), actions=acts)

        def to_u8(t):
            t = ((t.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
            return t.permute(0, 2, 3, 4, 1).cpu().numpy()[0]

        pred = to_u8(frames[:, :, ctx.shape[2]:].float())
        truth = to_u8(gt.float())
        rows = [np.concatenate([truth[i], fgap, pred[i]], axis=1) for i in range(len(truth))]
        rows_all.append(rows)
        # horizontal timeline canvas for this segment
        def strip(imgs):
            parts = []
            for i, im in enumerate(imgs):
                if i:
                    parts.append(fgap)
                parts.append(im)
            return np.concatenate(parts, axis=1)
        top, bot = strip(list(truth)), strip(list(pred))
        rowgap = np.full((3, top.shape[1], 3), 30, np.uint8)
        seg_canvases.append(np.concatenate([top, rowgap, bot], axis=0))
        png = np.repeat(np.repeat(seg_canvases[-1], 4, axis=0), 4, axis=1)
        cv2.imwrite(str(d / f"step_{step:07d}_s{k}.png"), cv2.cvtColor(png, cv2.COLOR_RGB2BGR))
    # one MP4 per segment so the dashboard shows 3 separate videos per step
    for k, rows in enumerate(rows_all):
        h, w = rows[0].shape[:2]
        path = d / f"step_{step:07d}_s{k}.mp4"
        ff = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{w * scale}x{h * scale}", "-r", "20", "-i", "-",
             "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE,
        )
        for _ in range(3):
            for r in rows:
                big = np.repeat(np.repeat(r, scale, axis=0), scale, axis=1)
                ff.stdin.write(big.tobytes())
        ff.stdin.close()
        ff.wait()
    return time.time() - t0


def evaluate_val(model, val_x, val_act_t, val_ctx, val_gt, cfg, dev):
    """Return (flow loss at fixed t, PSNR of one chunk with GT actions)."""
    C, T = cfg["data"]["context"], cfg["data"]["target"]
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16,
                                         enabled=dev.type == "cuda"):
        t = torch.linspace(0.05, 0.95, 8, device=dev).repeat(
            (len(val_x) + 7) // 8)[: len(val_x)]
        loss_gen = torch.Generator(device=dev).manual_seed(
            int(cfg["train"].get("eval_seed", 777)) + 101)
        noisy, x0_target = corrupt(val_x[:, :, C:], t, generator=loss_gen)
        inp = torch.cat([val_x[:, :, :C], noisy], dim=2)
        bits = action_bits(val_act_t)
        if int(cfg["model"].get("in_ch", 3)) > 3:
            chan = bits.permute(0, 2, 1)[:, :, :, None, None].expand(
                -1, -1, -1, val_x.shape[-2], val_x.shape[-1])
            cond = torch.zeros(val_x.shape[0], 6, val_x.shape[2],
                               val_x.shape[-2], val_x.shape[-1], device=dev)
            cond[:, :, C:] = chan
            inp = torch.cat([inp, cond], dim=1)
        pred = model(inp, t, act=bits if getattr(model, "action_embed", False) else None)[:, :, -T:]
        loss = F.mse_loss(pred.float(), x0_target.float()).item()
        B, _, _, H, W = val_ctx.shape
        g = torch.Generator(device="cpu").manual_seed(
            int(cfg["train"].get("eval_seed", 777)))
        eps = torch.randn(B, 3, T, H, W, generator=g).to(dev)
        pred_chunk = sample_chunk(model, val_ctx,
                                  steps=cfg["train"].get("eval_steps", 8),
                                  actions=val_act_t, eps=eps)
        psnr = _psnr(pred_chunk.float(), val_gt.float())
        per_h = {h + 1: _psnr(pred_chunk[:, :, h].float(), val_gt[:, :, h].float())
                 for h in range(T)}
    model.train()
    return loss, psnr, per_h


def train(cfg, resume=False, stop_at=None):
    torch.manual_seed(cfg.get("seed", 0))
    tn = cfg["train"]
    dn = cfg["data"]
    end_step = int(stop_at) if stop_at else int(tn["steps"])
    dev = require_accelerator("train")
    print(f"device: {describe(dev)}")
    auto_state = _auto_commit_init(cfg) if tn.get("auto_commit", False) else {}
    out = Path(tn["out"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    C, T = dn["context"], dn["target"]
    ds = WindowDataset(
        dn["shards"], context=C, target=T, files_split="train",
        valid_root=dn.get("valid"), valid_split="train",
        actions_root=dn.get("actions"), event_frames=dn.get("event_frames"),
        novelty_root=dn.get("novelty"),
        use_event_weights=tn.get("event_weights", True),
        use_dedup=tn.get("dedup", True),
        dedup_threshold=float(tn.get("dedup_threshold", 0.3)),
        dedup_factor=float(tn.get("dedup_factor", 0.5)),
        preload_shards=bool(dn.get("preload", False)),
        extra=int(dn.get("window_extra", 0)),
    )
    print("train dataset:", ds.stats())
    _am = dict(tn.get("action_mix") or {})
    bank_ds = None
    if _am.get("enabled"):
        bank_ds = ActionBankDataset(
            _am.get("bank", "data/engine_bank/l1_branch_bank.npz"),
            context=C, target=T,
            holdout_from=int(_am.get("holdout_from", 48)),
            seed=int(cfg.get("seed", 0)),
        )
        global _ACTION_BANK_DS
        _ACTION_BANK_DS = bank_ds
        print(f"action bank: {len(bank_ds)} clips from states "
              f"<{_am.get('holdout_from', 48)} (replace={_am.get('replace', True)})")

    val = WindowDataset(
        dn["shards"], context=C, target=T, files_split="train",
        valid_root=dn.get("valid"), valid_split="val",
        actions_root=dn.get("actions"), use_event_weights=False, use_dedup=False,
        extra=0,
    )
    print("val dataset:", val.stats())
    test = WindowDataset(
        dn["shards"], context=C, target=T, files_split="test",
        valid_root=dn.get("valid"), valid_split="test",
        actions_root=dn.get("actions"), use_event_weights=False, use_dedup=False,
        extra=0,
    )
    print("test dataset:", test.stats())

    start_step = 0
    ckpt = out / "last.pt"
    _require_resume_ckpt(resume, ckpt)
    if resume and ckpt.exists():
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        start_step = int(ck["step"])
        print(f"resume at step {start_step}")

    sampler = WeightedWindowSampler(
        ds, tn["batch_size"], tn["steps"], seed=cfg.get("seed", 0),
        idle_frac=tn.get("idle_frac", 0.0), skip=start_step,
    )
    dl = DataLoader(
        ds, batch_sampler=sampler,
        num_workers=dn["workers"], pin_memory=True,
        persistent_workers=dn["workers"] > 0,
        prefetch_factor=4 if dn["workers"] > 0 else None,
    )

    model = build_model(cfg).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model {n_params / 1e6:.2f}M params | windows {len(ds)} | steps {tn['steps']}")

    opt = torch.optim.AdamW(model.parameters(), lr=tn["lr"],
                            weight_decay=tn["weight_decay"], betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda", enabled=bool(tn["fp16"]) and dev.type == "cuda")
    init_from = cfg.get("init_from")
    if init_from and not resume and not Path(init_from).exists():
        raise SystemExit(f"init_from configured but missing: {init_from}")
    if init_from and Path(init_from).exists() and not resume:
        ic = torch.load(init_from, map_location="cpu", weights_only=False)
        sd = ic.get("ema") or ic.get("model")
        try:
            model.load_state_dict(sd)
        except RuntimeError:
            # allow newly added params (e.g. post_conv) to start from their init
            res = model.load_state_dict(sd, strict=False)
            missing = set(res.missing_keys)
            unexpected = set(res.unexpected_keys)
            allowed = {"post.weight", "post.bias"}
            if not missing.issubset(allowed) or unexpected:
                raise RuntimeError(
                    f"checkpoint mismatch: missing={sorted(missing)} "
                    f"unexpected={sorted(unexpected)}")
            print(f"init from {init_from} (step {ic.get('step')}); "
                  f"new params init: {sorted(missing)}")
        print(f"init from {init_from} (step {ic.get('step')})")
    ema = EMA(model, tn["ema"])

    if resume and ckpt.exists():
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        ema.shadow = {k: v.to(dev) for k, v in ck["ema"].items()}
        if ck.get("opt"):
            opt.load_state_dict(ck["opt"])
        if ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        rng = ck.get("rng")
        if rng:
            try:
                torch.set_rng_state(rng["torch"])
                np.random.set_state(rng["numpy"])
                random.setstate(rng["random"])
                if torch.cuda.is_available() and rng.get("cuda"):
                    torch.cuda.set_rng_state_all(rng["cuda"])
                if rng.get("action_bank") is not None and _ACTION_BANK_DS is not None:
                    _ACTION_BANK_DS.rng.bit_generator.state = rng["action_bank"]
            except Exception as e:
                print(f"  rng restore skipped: {e}")
        bp = out / "best.pt"
        if bp.exists():
            try:
                best_psnr = float(torch.load(bp, map_location="cpu",
                                             weights_only=False).get("best_psnr", 0.0))
            except Exception:
                pass

    # fixed val tensors
    val_x, val_act = _val_batch(val, tn.get("val_limit", 64), dev)
    val_x, val_act = val_x[:, :, :C + T], val_act[:, :C + T]
    val_ctx = val_x[:, :, :C]
    val_gt = val_x[:, :, C:]
    val_act_t = target_actions(val_act, C, T)
    test_x, test_act = _val_batch(test, tn.get("test_limit", 32), dev)
    test_x, test_act = test_x[:, :, :C + T], test_act[:, :C + T]
    test_ctx = test_x[:, :, :C]
    test_gt = test_x[:, :, C:]
    test_act_t = target_actions(test_act, C, T)
    sample_clips = _build_sample_clips(val, cfg, dev, tn.get("sample_chunks", 2), n=3)
    long_sample = _build_long_sample(val, cfg, dev, chunks=15)
    roll5_clips = _build_roll5_clips(val, cfg, dev, chunks=5, n=16)
    sample_every = int(tn.get("sample_every_steps", 2500))
    sample_time = 0.0
    next_sample = 0

    log_path = out / "log.csv"
    metrics_path = out / "metrics.csv"
    test_metrics_path = out / "test_metrics.csv"
    log_cols = ["step", "loss", "lr", "s_per_step", "grad_norm", "gpu_mem_mb",
                "loss_ema", "aux_loss", "aux_n", "depth_max"]
    h_cols = [f"val_h{h}" for h in range(1, T + 1)] + \
             [f"test_h{h}" for h in range(1, T + 1)]
    base_cols = ["step", "val_loss", "val_psnr", "test_loss", "test_psnr"] + \
        h_cols + ["eval_steps"]
    roll_cols = ["roll5_h4", "roll5_h4_repeat", "roll5_h8", "roll5_h8_repeat",
                 "roll5_h12", "roll5_h12_repeat", "roll5_h16", "roll5_h16_repeat",
                 "roll5_h20", "roll5_h20_repeat"]
    all_cols = base_cols + roll_cols
    test_cols = ["step", "test_loss", "test_psnr"] + \
        [f"test_h{h}" for h in range(1, T + 1)]
    f, w = _open_csv(log_path, log_cols, resume)
    fm, wm = _open_csv(metrics_path, all_cols, resume)
    ftm, wtm = _open_csv(test_metrics_path, test_cols, resume)

    def _write_test_row(step_i, loss_i, psnr_i, per_h_i):
        _flush_csv_row(ftm, [step_i, f"{loss_i:.6f}", f"{psnr_i:.3f}"] +
                       [f"{per_h_i[h]:.3f}" for h in range(1, T + 1)])

    model.train()
    t0 = time.time()
    t_start = time.time()
    run_loss = 0.0
    n_run = 0
    step_time_sum = 0.0
    loss_ema = None
    step_dt_ema = 0.06  # s/step, EMA (used by the sample-budget calculator)
    step = start_step
    if "best_psnr" not in locals():
        best_psnr = -1e9
    keep_ckpts = int(tn.get("keep_ckpts", 3))
    test_every = int(tn.get("test_every", 0))
    recent = deque()
    if resume:

        def _ck_step(path):
            try:
                return int(path.stem.rsplit("_", 1)[1])
            except (IndexError, ValueError):
                return -1

        existing = sorted([q for q in out.glob("ckpt_*.pt") if _ck_step(q) >= 0],
                          key=_ck_step)
        while len(existing) > keep_ckpts:
            try:
                existing.pop(0).unlink()
            except OSError:
                pass
        recent.extend(existing)
    fp16 = bool(tn["fp16"]) and dev.type == "cuda"
    grad_ckpt = bool(tn["grad_ckpt"])
    act_drop = float(tn.get("action_dropout", 0.0))
    ctx_noise_p = float(tn.get("context_noise", 0.0))
    ctx_noise_sigma = float(tn.get("context_noise_sigma", 0.05))
    stale_p = float(tn.get("context_stale_p", 0.0))

    done = step >= tn["steps"]
    while not done:
        for batch in _rng_isolate(lambda: iter(dl)):
            t_batch = time.time()
            lr = lr_at(step, tn["lr"], tn["warmup"], tn["steps"])
            for g in opt.param_groups:
                g["lr"] = lr

            frames, act = batch
            frames = frames.to(dev, non_blocking=True)
            act = act.to(dev, non_blocking=True)
            aux_rows = int(frames.shape[0])
            if bank_ds is not None:
                n_bank = min(int(_am.get("n_bank", 2)), int(frames.shape[0]) - 1)
                n_base = int(frames.shape[0]) - n_bank
                aux_rows = n_base
                if _am.get("replace", True):
                    _smp = getattr(bank_ds, "sample_matched", None) or bank_ds.sample
                    bf, ba = _smp(n_bank)
                    bf, ba = bf.to(dev), ba.to(dev)
                    win = int(frames.shape[2])
                    if bf.shape[2] < win:
                        pad = win - int(bf.shape[2])
                        bf = torch.cat([bf, bf[:, :, -1:].expand(-1, -1, pad, -1, -1)], dim=2)
                        ba = torch.cat([ba, ba[:, -1:].expand(-1, pad)], dim=1)
                    frames = torch.cat([frames[:n_base], bf], dim=0)
                    act = torch.cat([act[:n_base], ba], dim=0)
            # horizontal mirror augmentation: flip frames and swap LEFT/RIGHT
            # bits in the raw masks before any conditioning path is built
            mirror_p = float(tn.get("mirror_p", 0.0))
            if mirror_p > 0.0:
                mir = (torch.rand(frames.shape[0], device=dev) < mirror_p)
                if bool(mir.any()):
                    frames = torch.where(mir.view(-1, 1, 1, 1, 1), frames.flip(-1), frames)
                    l = act & 1
                    r = (act >> 1) & 1
                    swapped = (act & ~3) | (r << 0) | (l << 1)
                    act = torch.where(mir.view(-1, 1), swapped, act)
            win = frames.shape[2]
            extra = win - (C + T)
            ctx, gt1 = frames[:, :, :C], frames[:, :, C:C + T]

            # context corruption to reduce exposure bias
            if ctx_noise_p > 0.0:
                m = (torch.rand(frames.shape[0], 1, 1, 1, 1, device=dev) < ctx_noise_p).float()
                ctx = ctx + m * (torch.randn_like(ctx) * ctx_noise_sigma)
            if stale_p > 0.0 and C > 2:
                m = (torch.rand(frames.shape[0], 1, 1, 1, 1, device=dev) < stale_p).float()
                ctx = ctx * (1 - m) + ctx[:, :, -2:-1].expand_as(ctx) * m

            t = torch.rand(frames.shape[0], device=dev)
            # codex: supervise the deployment endpoint t=1 on a fraction of
            # examples (one-step sampler starts from pure noise at t=1)
            t1_frac = float(tn.get("t1_frac", 0.0))
            if t1_frac > 0.0:
                m1 = (torch.rand(frames.shape[0], device=dev) < t1_frac).float()
                t = t * (1.0 - m1) + m1
            noisy, x0_target = corrupt(gt1, t)
            n_frames = C + T
            inp = torch.cat([ctx, noisy], dim=2)

            a_t = target_actions(act, C, T)  # mask logged at f drives f -> f+1
            bits = torch.stack([((a_t >> i) & 1).float() for i in range(6)], dim=-1)  # (B,T,6)
            keep = None
            if act_drop > 0.0:
                keep = (torch.rand(frames.shape[0], 1, 1, device=dev) > act_drop).float()
            if keep is not None:
                bits_model = bits * keep
                b_chan = bits * keep
            else:
                bits_model, b_chan = bits, bits
            if int(cfg["model"].get("in_ch", 3)) > 3:
                chan = b_chan.permute(0, 2, 1)[:, :, :, None, None].expand(
                    -1, -1, -1, frames.shape[-2], frames.shape[-1])
                cond = torch.zeros(frames.shape[0], 6, n_frames,
                                   frames.shape[-2], frames.shape[-1], device=dev)
                cond[:, :, C:] = chan
                inp = torch.cat([inp, cond], dim=1)

            with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
                pred = model(inp, t, grad_ckpt=grad_ckpt, act=bits_model)[:, :, -T:]
                loss = F.mse_loss(pred.float(), x0_target.float())
                gw = float(tn.get("grad_loss", 0.0))
                mw = float(tn.get("motion_loss", 0.0))
                if mw > 0.0:
                    loss = loss + mw * _motion_loss(pred.float(), x0_target.float())
                if gw > 0.0:
                    # edge/anti-blur loss: L1 on horizontal + vertical RGB gradients
                    pf, tf = pred.float(), x0_target.float()
                    gx = (pf[..., :, 1:] - pf[..., :, :-1]) - (tf[..., :, 1:] - tf[..., :, :-1])
                    gy = (pf[..., 1:, :] - pf[..., :-1, :]) - (tf[..., 1:, :] - tf[..., :-1, :])
                    loss = loss + gw * 0.5 * (gx.abs().mean() + gy.abs().mean())

            # ---- multi-chunk generated-context stability training
            _save_rows = (frames, ctx, act)
            if aux_rows < int(frames.shape[0]):
                frames, ctx, act = frames[:aux_rows], ctx[:aux_rows], act[:aux_rows]
            sched = tn.get("sched_sampling")
            if sched and extra >= T and step >= int(sched.get("start", 0)):
                p_max = float(sched.get("p_max", 0.25))
                ramp = max(1, int(sched.get("ramp_steps", 2000)))
                frac = min(1.0, max(0.0, (step - int(sched.get("start", 0))) / ramp))
                p_sched = p_max * frac
                max_prev = min(int(sched.get("max_prev_chunks", 1)),
                               max(1, extra // T))
                cap = 1 + int(round(frac * (max_prev - 1)))
                cap = min(cap, max_prev)
                # half at the cap, half uniform 1..cap (same in both arms)
                if torch.rand(1).item() < 0.5:
                    depth = cap
                else:
                    depth = int(torch.randint(1, cap + 1, (1,)).item())
                if p_sched > 0 and torch.rand(1).item() < p_sched:
                    ctrl = str(sched.get("control", "gen"))
                    tgt_off = C + depth * T
                    if ctrl == "gt":
                        # matched control: GT context of the same depth, no prefix
                        ctx2 = frames[:, :, tgt_off - C:tgt_off].detach()
                    else:
                        # clean seed context (primary-loss augmentations are not reused)
                        cur = frames[:, :, :C].detach()
                        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16,
                                                             enabled=fp16):
                            for j in range(depth):
                                a_j = target_actions(act, C + j * T, T)
                                g_j = sample_chunk(model, cur, steps=1, actions=a_j)
                                cur = torch.cat([cur[:, :, T:], g_j.detach()], dim=2)
                        ctx2 = cur
                    gt2 = frames[:, :, tgt_off:tgt_off + T]
                    a2 = target_actions(act, tgt_off, T)
                    bits2 = torch.stack([((a2 >> i) & 1).float() for i in range(6)], dim=-1)
                    if keep is not None:
                        bits2 = bits2 * keep[:bits2.shape[0]]
                    # supervised chunk at deployment endpoint t=1, fresh noise
                    noisy2 = torch.randn_like(gt2)
                    inp2 = torch.cat([ctx2, noisy2], dim=2)
                    if int(cfg["model"].get("in_ch", 3)) > 3:
                        chan2 = bits2.permute(0, 2, 1)[:, :, :, None, None].expand(
                            -1, -1, -1, frames.shape[-2], frames.shape[-1])
                        cond2 = torch.zeros(frames.shape[0], 6, n_frames,
                                            frames.shape[-2], frames.shape[-1], device=dev)
                        cond2[:, :, C:] = chan2
                        inp2 = torch.cat([inp2, cond2], dim=1)
                    t2 = torch.ones(frames.shape[0], device=dev)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
                        pred2 = model(inp2, t2, grad_ckpt=grad_ckpt, act=bits2)[:, :, -T:]
                        aux = F.mse_loss(pred2.float(), gt2.float())
                        if mw > 0.0:
                            aux = aux + mw * _motion_loss(pred2.float(), gt2.float())
                        loss = loss + float(sched.get("weight", 0.5)) * aux
                    aux_sum = locals().get("aux_sum", 0.0) + float(aux.item())
                    aux_cnt = locals().get("aux_cnt", 0) + 1
                    depth_counts = locals().get("depth_counts", {})
                    depth_counts[depth] = depth_counts.get(depth, 0) + 1

            if aux_rows < int(_save_rows[0].shape[0]):
                frames, ctx, act = _save_rows
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            scaler.step(opt)
            scaler.update()
            ema.update(model)
            step_time_sum += time.time() - t_batch

            step += 1
            lv = loss.item()
            loss_ema = lv if loss_ema is None else 0.99 * loss_ema + 0.01 * lv
            run_loss += lv
            n_run += 1

            if step % tn["log_every"] == 0:
                dt = step_time_sum / n_run
                step_dt_ema = 0.9 * step_dt_ema + 0.1 * dt
                print(f"step {step:7d} | loss {run_loss / n_run:.4f} | lr {lr:.2e} | {dt:.3f}s/step", end="")
                if locals().get("aux_cnt", 0):
                    print(f" | aux {locals().get('aux_sum', 0.0) / locals()['aux_cnt']:.4f}"
                          f" n={locals()['aux_cnt']} depths={dict(sorted(locals().get('depth_counts', {}).items()))}",
                          end="")
                print()
                _an = locals().get("aux_cnt", 0)
                _al = locals().get("aux_sum", 0.0) / _an if _an else ""
                _dc = locals().get("depth_counts", {})
                _dm = max(_dc) if _dc else ""
                aux_sum, aux_cnt, depth_counts = 0.0, 0, {}
                gpu_mb = torch.cuda.max_memory_allocated() / 1e6 if dev.type == "cuda" else 0.0
                w.writerow([step, f"{run_loss / n_run:.6f}", f"{lr:.3e}", f"{dt:.4f}",
                            f"{gnorm:.3f}", f"{gpu_mb:.1f}", f"{loss_ema:.6f}",
                            f"{_al:.6f}" if _al != "" else "", _an, _dm])
                f.flush()
                try:
                    stats = {"step": step, "ts": time.time(), "s_per_step": round(dt, 4)}
                    if dev.type == "mps":
                        stats["mem_used_mb"] = round(torch.mps.current_allocated_memory() / 1e6, 1)
                        stats["mem_driver_mb"] = round(torch.mps.driver_allocated_memory() / 1e6, 1)
                    elif dev.type == "cuda":
                        stats["mem_used_mb"] = round(torch.cuda.memory_allocated() / 1e6, 1)
                        stats["mem_reserved_mb"] = round(torch.cuda.memory_reserved() / 1e6, 1)
                    tmp_s = out / "runtime.json.tmp"
                    tmp_s.write_text(json.dumps(stats))
                    os.replace(tmp_s, out / "runtime.json")
                except Exception:
                    pass
                t0, run_loss, n_run = time.time(), 0.0, 0
                step_time_sum = 0.0

            if _should_eval(step, end_step, tn.get("eval_every", 10000)):
                # evaluate EMA weights without disturbing training weights
                cur = {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(ema.shadow)
                vloss, vpsnr, vh = _rng_isolate(
                    evaluate_val, model, val_x, val_act_t, val_ctx, val_gt, cfg, dev)
                do_test = _should_test(step, end_step, test_every)
                if do_test:
                    tloss, tpsnr, th = _rng_isolate(
                        evaluate_val, model, test_x, test_act_t, test_ctx, test_gt,
                        cfg, dev)
                else:
                    tloss = tpsnr = float("nan")
                    th = {h: float("nan") for h in range(1, T + 1)}
                if do_test:
                    _write_test_row(step, tloss, tpsnr, th)
                ts = 0.0
                if sample_clips and (step >= next_sample or step >= end_step):
                    ts = _rng_isolate(_save_sample_video, model, sample_clips,
                                      cfg, out, step, dev)
                    if long_sample is not None:
                        ts += _rng_isolate(_save_long_rollout, model, long_sample,
                                           cfg, out, step, dev)
                    sample_time += ts
                    t_elapsed = max(1e-6, time.time() - t_start)
                    budget = float(tn.get("sample_budget", 0.05))
                    need = int(ts / (budget * max(1e-3, step_dt_ema))) + 1
                    sample_every = max(int(tn.get("sample_every_steps", 1500)), need, 250)
                    next_sample = step + sample_every
                    print(f"  sample video {ts:.2f}s | overhead {100*sample_time/t_elapsed:.2f}%"
                          f" | next at {next_sample}")
                model.train()
                r5 = (_rng_isolate(_evaluate_roll5, model, roll5_clips, cfg, dev)
                      if roll5_clips else {})
                model.load_state_dict(cur)
                vhs = " ".join(f"h{h}={vh[h]:.2f}" for h in sorted(vh))
                print(f"  val loss {vloss:.4f} | val PSNR@h{T} {vpsnr:.2f} dB"
                      f" ({vhs}) | test loss {tloss:.4f} | test PSNR@h{T} {tpsnr:.2f} dB")
                if r5:
                    print("  roll5 PSNR " + " ".join(
                        f"{k}={v:.2f}" for k, v in r5.items() if not k.endswith("_repeat")))
                row = [step, f"{vloss:.6f}", f"{vpsnr:.3f}",
                       f"{tloss:.6f}" if do_test else "",
                       f"{tpsnr:.3f}" if do_test else ""]
                row += [f"{vh[h]:.3f}" for h in range(1, T + 1)]
                row += [f"{th[h]:.3f}" if do_test else "" for h in range(1, T + 1)]
                row += [int(tn.get("eval_steps", 8))]
                row += [f"{r5.get(c, ''):.3f}" if isinstance(r5.get(c), float) else ""
                        for c in roll_cols]
                wm.writerow(row)
                fm.flush()
                # kill-safety: overwrite (not rotate) last/ema each eval
                _save(out / "last.pt", model, ema, opt, scaler, step, cfg)
                tmp = out / "ema.pt.tmp"
                torch.save({"ema": ema.state_dict(), "step": step, "cfg": cfg}, tmp)
                os.replace(tmp, out / "ema.pt")
                if vpsnr > best_psnr:
                    best_psnr = vpsnr
                    _bt = out / "best.pt.tmp"
                    torch.save({"ema": ema.state_dict(), "step": step, "cfg": cfg,
                                "best_psnr": float(vpsnr)}, _bt)
                    os.replace(_bt, out / "best.pt")
                    print(f"  new best val PSNR {best_psnr:.2f} dB")
                if auto_state and step < end_step:
                    _auto_commit_results(out, cfg, step, auto_state)

            # periodic test row is written (and fsynced) BEFORE any
            # checkpoint/last.pt save at this step, so an interrupt here
            # cannot drop a due test row.
            will_eval = _should_eval(step, end_step,
                                     tn.get("eval_every", 10000))
            if _periodic_test_due(step, end_step, test_every, will_eval):
                cur_t = {k: v.detach().clone()
                         for k, v in model.state_dict().items()}
                model.load_state_dict(ema.shadow)
                tl, tp, thh = _rng_isolate(
                    evaluate_val, model, test_x, test_act_t, test_ctx,
                    test_gt, cfg, dev)
                model.load_state_dict(cur_t)
                _write_test_row(step, tl, tp, thh)
                model.train()
                print(f"  periodic test (off eval grid) step {step}: "
                      f"test PSNR@h{T} {tp:.2f} dB")

            if step % tn["ckpt_every"] == 0 or step >= end_step:
                path = out / f"ckpt_{step:07d}.pt"
                _save(path, model, ema, opt, scaler, step, cfg)
                recent.append(path)
                _rotate_checkpoints(recent, keep_ckpts)
                _save(out / "last.pt", model, ema, opt, scaler, step, cfg)
                torch.save({"ema": ema.state_dict(), "step": step, "cfg": cfg},
                           out / "ema.pt")

            if step >= end_step:
                done = True
                break

    _save(out / "final.pt", model, ema, opt, scaler, step, cfg)
    if auto_state:
        _auto_commit_results(out, cfg, step, auto_state, final=True)
    torch.save({"ema": ema.state_dict(), "step": step, "cfg": cfg}, out / "ema.pt")
    f.close()
    fm.close()
    ftm.close()
    print(f"done at step {step}; weights in {out}")
