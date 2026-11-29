"""Dashboard media for the diffusion-forcing transformer, matching the standing convention.

AGENTS.md: every run writes ``samples/`` with ``compare_stepNNNNNNN_ctxK_3s.mp4`` (GT | model side by
side) and ``train_gt_NNNNNNN_ctxK_3s.mp4`` (ground truth), rendered from the EMA weights, with
``--media-every 500 --media-contexts 5``. The dashboard auto-discovers those names, so this module
produces exactly them and nothing bespoke.

The clip policy is checkpoint-independent: the same windows, the same start offsets and the same GT
actions are rolled out for every checkpoint, so successive samples are comparable. Only the sampler
noise varies with the step, which stops successive samples looking frozen.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import torch

FPS = 16
HORIZON = 48          # 3 s at 16 Hz
SEP = 2               # separator pixels between GT and model panels


def _write_video(frames, path, fps=FPS):
    h, w = frames[0].shape[:2]
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-framerate", str(fps), "-i", "-",
           "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    proc.wait()


def _to_u8(x):
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).cpu().numpy()


def choose_contexts(root, n=5, horizon=HORIZON, start=40):
    """Deterministic clip policy: first n eligible test-split runs, fixed start offset."""
    root = Path(root)
    picked = []
    for split in ("test", "train"):
        sdir, adir = root / "shards" / split, root / "actions" / split
        if not sdir.is_dir():
            continue
        for f in sorted(sdir.glob("*.npy")):
            if len(picked) >= n:
                break
            arr = np.load(f, mmap_mode="r")
            if arr.shape[0] < start + horizon + 8:
                continue
            picked.append({"name": f.stem, "split": split, "start": start,
                           "shards": str(f), "actions": str(adir / f.name)})
    return picked


@torch.no_grad()
def write_media_dit(net, data_root, out, step, contexts=5, horizon=HORIZON):
    """Render GT|model compare videos and GT videos for `contexts` fixed windows."""
    smp = Path(out) / "samples"
    smp.mkdir(parents=True, exist_ok=True)
    clips = choose_contexts(data_root, n=contexts, horizon=horizon)
    if not clips:
        print("[media] no eligible clips found under %s" % data_root, flush=True)
        return []
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    written = []
    manifest = {"step": int(step), "horizon": horizon, "fps": FPS,
                "policy": "first eligible runs sorted, fixed start", "clips": clips}
    for ctx_i, c in enumerate(clips):
        frames = np.load(c["shards"])
        acts = np.load(c["actions"])
        s = c["start"]
        raw = np.concatenate([acts[:1], acts[:-1]])      # stored acts[i] = mask[i+1]
        ctx_f = frames[s - 3:s + 1]
        gt = frames[s + 1:s + 1 + horizon]
        plan = raw[s:s + horizon]                          # GT actions for the rollout
        obs = torch.from_numpy(ctx_f.astype(np.float32) / 127.5 - 1.0).permute(0, 3, 1, 2)[None].to(dev)
        hist = [int(raw[s - 4 + j]) if s - 4 + j >= 0 else 0 for j in range(4)]
        seq = []
        for k in range(horizon):
            slots = torch.tensor([hist[-4:] + [int(plan[k])]], dtype=torch.long, device=dev)
            nxt = net.next(obs, slots, noise_seed=90000 + step + k + 17 * ctx_i)
            seq.append(_to_u8(nxt)[0].transpose(1, 2, 0))   # (3,H,W) -> (H,W,3)
            hist.append(int(plan[k]))
            obs = torch.cat([obs[:, 1:], nxt[:, None]], dim=1)
        model_u8 = np.stack(seq)
        both = []
        for a, b in zip(gt, model_u8):
            gap = np.zeros((a.shape[0], SEP, 3), dtype=np.uint8)
            pair = np.concatenate([a, gap, b], axis=1)
            # same labelling as the U-Net media path, so a panel is never ambiguous
            import cv2 as _cv
            _cv.putText(pair, "GT", (2, 9), _cv.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
            _cv.putText(pair, "MODEL", (a.shape[1] + 2, 9), _cv.FONT_HERSHEY_SIMPLEX, 0.3,
                        (255, 255, 255), 1)
            both.append(pair)
        fn_cmp = "compare_step%07d_ctx%d_3s.mp4" % (step, ctx_i)
        fn_gt = "train_gt_%07d_ctx%d_3s.mp4" % (step, ctx_i)
        _write_video(both, smp / fn_cmp)
        gt_labeled = []
        for a in gt:
            f = a.copy()
            import cv2 as _cv
            _cv.putText(f, "GT", (2, 9), _cv.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
            gt_labeled.append(f)
        _write_video(gt_labeled, smp / fn_gt)
        # 0.75 s upscaled loop for the dashboard's small grid (same naming as the U-Net runs)
        fn_short = "short_%07d_ctx%d_12f.mp4" % (step, ctx_i)
        try:
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(smp / fn_cmp),
                            "-frames:v", "12", "-an",
                            "-vf", "scale=iw*2:ih*2:flags=neighbor",
                            "-r", str(FPS), "-c:v", "libx264", "-preset", "ultrafast",
                            "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                            str(smp / fn_short)], check=True)
            written.append(fn_short)
        except Exception as exc:
            print("[media] short clip failed: %s" % exc, flush=True)
        grid = np.concatenate([both[i] for i in range(0, len(both), max(1, len(both) // 4))][:4], axis=0)
        try:
            import cv2
            cv2.imwrite(str(smp / ("compare_step%07d_ctx%d_3s_grid.png" % (step, ctx_i))),
                        cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
        except Exception:
            pass
        written += [fn_cmp, fn_gt]
        print("[media] step %d ctx %d -> %s" % (step, ctx_i, fn_cmp), flush=True)
    (smp / "media_manifest.json").write_text(json.dumps(manifest, indent=1))
    return written


if __name__ == "__main__":
    import argparse
    from gamewm.models.loader96 import load_net
    ap = argparse.ArgumentParser(description="backfill dashboard media for a dit96 checkpoint")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--contexts", type=int, default=5)
    ap.add_argument("--horizon", type=int, default=HORIZON)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = load_net(a.ckpt, dev)
    step = int(net.step or 0)
    w = write_media_dit(net, a.data_root, a.out, step, contexts=a.contexts, horizon=a.horizon)
    print("wrote %d files for step %d" % (len(w), step))
