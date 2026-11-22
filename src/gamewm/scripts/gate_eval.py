"""Gate evaluation before the long run.

Checks (all on the same stratified windows):
  1. sampled PSNR/MSE at h=1..4 vs repeat-last baseline
  2. per-t x0 MSE (is the model actually denoising across noise levels?)
  3. context ablation (real vs zeroed context) -- proves context is used
  4. paired action counterfactuals on chunks with >=2 distinct masks
     (GT vs zero vs bit-flipped), plus a different-noise-draw control

    python -m gamewm.scripts.gate_eval --ckpt data/ckpt/l1_x0_pilot/best.pt \
        --out reports/gate_pilot.md
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from gamewm.data.dataset import WindowDataset
from gamewm.diffusion.flow import (action_bits, corrupt, sample_chunk,
                                   target_actions)
from gamewm.train.loop import build_model
from gamewm.platform import describe, get_device, require_accelerator


def to_t(x, dev):
    return x.unsqueeze(0).to(dev)


def psnr(mse):
    return 10.0 * np.log10(4.0 / max(mse, 1e-3))


def stratified_windows(ds, n):
    wins = []
    for i in range(len(ds.files)):
        starts = ds.start_of[ds.shard_of == i]
        if len(starts):
            wins.append((i, int(starts[len(starts) // 2])))
        if len(wins) >= n:
            break
    return wins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="data/ckpt/l1_x0_pilot/best.pt")
    ap.add_argument("--limit", type=int, default=48)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--out", default="reports/gate_pilot.md")
    args = ap.parse_args()

    dev = require_accelerator("gate_eval")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    obj = cfg.get("train", {}).get("objective", "velocity")
    if obj != "x0":
        raise SystemExit(f"checkpoint objective={obj!r}; gate expects x0")
    model = build_model(cfg).to(dev)
    model.load_state_dict(ck.get("ema") or ck["model"])
    model.eval()
    C, T = cfg["data"]["context"], cfg["data"]["target"]
    root = "data/supertux_l1_48"

    def ds_for(split, vdir):
        return WindowDataset(f"{root}/shards", context=C, target=T, files_split=split,
                             valid_root=f"{root}/valid", valid_split=vdir,
                             actions_root=f"{root}/actions",
                             use_event_weights=False, use_dedup=False)

    rows = {}
    for split, vdir in (("val", "val"), ("test", "test")):
        ds = ds_for("train" if split == "val" else "test", vdir)
        wins = stratified_windows(ds, args.limit)
        rep, m8, m2, m1, m3, m4 = [], [], [], [], [], []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16,
                                             enabled=dev.type == "cuda"):
            for i, s in wins:
                x, a = ds._window(i, s)
                ctx, gt = to_t(x[:, :C], dev), to_t(x[:, C:], dev)
                act = to_t(target_actions(a, C, T).long(), dev)
                last = ctx[:, :, -1:]
                p = sample_chunk(model, ctx, steps=args.steps, actions=act)
                for store, h in ((m1, 1), (m2, 2), (m3, 3), (m4, 4)):
                    store.append(((p[:, :, h - 1] - gt[:, :, h - 1]) ** 2).mean().item())
                rep.append(((last - gt) ** 2).mean().item())
                m8.append(((p - gt) ** 2).mean().item())
        rows[split] = {
            "n": len(wins),
            "repeat_mse": float(np.mean(rep)), "repeat_psnr": psnr(float(np.mean(rep))),
            "model_mse": float(np.mean(m8)), "model_psnr": psnr(float(np.mean(m8))),
            "h1_psnr": psnr(float(np.mean(m1))), "h2_psnr": psnr(float(np.mean(m2))),
            "h3_psnr": psnr(float(np.mean(m3))), "h4_psnr": psnr(float(np.mean(m4))),
        }
        # per-t x0 MSE and context ablation on the same windows
        per_t = {}
        ctx_err = {}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16,
                                             enabled=dev.type == "cuda"):
            xs, acts = [], []
            for i, s in wins:
                x, a = ds._window(i, s)
                xs.append(x)
                acts.append(target_actions(a, C, T).long())
            X = torch.stack(xs).to(dev)
            A = torch.stack(acts).to(dev)
            ctx, gt = X[:, :, :C], X[:, :, C:]
            bits = action_bits(A)
            for tv in (0.3, 0.5, 0.7, 0.9):
                noisy, x0 = corrupt(gt, torch.full((len(X),), tv, device=dev))
                cond = torch.zeros(len(X), 6, C + T, X.shape[-2], X.shape[-1], device=dev)
                cond[:, :, C:] = bits.permute(0, 2, 1)[:, :, :, None, None].expand(
                    -1, -1, -1, X.shape[-2], X.shape[-1])
                inp = torch.cat([torch.cat([ctx, noisy], dim=2), cond], dim=1)
                pred = model(inp, torch.full((len(X),), tv, device=dev), act=bits)[:, :, -T:]
                per_t[str(tv)] = float(((pred.float() - x0) ** 2).mean().item())
                # zero context control
                zctx = torch.zeros_like(ctx)
                inp0 = torch.cat([torch.cat([zctx, noisy], dim=2), cond], dim=1)
                pred0 = model(inp0, torch.full((len(X),), tv, device=dev), act=bits)[:, :, -T:]
                ctx_err[str(tv)] = float(((pred0.float() - x0) ** 2).mean().item())
        rows[split]["x0_mse_per_t"] = per_t
        rows[split]["x0_mse_zero_context"] = ctx_err
        # action counterfactuals on chunks with >=2 distinct target masks
        sel = []
        for i, s in wins:
            x, a = ds._window(i, s)
            masks = target_actions(a, C, T).long()
            if len(torch.unique(masks)) >= 2:
                sel.append((i, s))
        sel = sel[: min(24, len(sel))]
        if sel:
            xs, acts = [], []
            for i, s in sel:
                x, a = ds._window(i, s)
                xs.append(x)
                acts.append(target_actions(a, C, T).long())
            X = torch.stack(xs).to(dev)
            A = torch.stack(acts).to(dev)
            ctx, gt = X[:, :, :C], X[:, :, C:]
            eps = torch.randn_like(gt)
            t = torch.full((len(X),), 0.5, device=dev)
            noisy = (1 - t.view(-1, 1, 1, 1, 1)) * gt + t.view(-1, 1, 1, 1, 1) * eps
            def pred_with(actions):
                bits = action_bits(actions)
                cond = torch.zeros(len(X), 6, C + T, X.shape[-2], X.shape[-1], device=dev)
                cond[:, :, C:] = bits.permute(0, 2, 1)[:, :, :, None, None].expand(
                    -1, -1, -1, X.shape[-2], X.shape[-1])
                inp = torch.cat([torch.cat([ctx, noisy], dim=2), cond], dim=1)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16,
                                                     enabled=dev.type == "cuda"):
                    return model(inp, t, act=bits)[:, :, -T:].float()
            base = pred_with(A)
            zero = pred_with(torch.zeros_like(A))
            flip = pred_with(torch.bitwise_xor(A, torch.tensor(3, device=dev)))
            # control: same actions, different noise draw
            eps2 = torch.randn_like(gt)
            noisy2 = (1 - t.view(-1, 1, 1, 1, 1)) * gt + t.view(-1, 1, 1, 1, 1) * eps2
            def pred_with_noise(nz):
                bits = action_bits(A)
                cond = torch.zeros(len(X), 6, C + T, X.shape[-2], X.shape[-1], device=dev)
                cond[:, :, C:] = bits.permute(0, 2, 1)[:, :, :, None, None].expand(
                    -1, -1, -1, X.shape[-2], X.shape[-1])
                inp = torch.cat([torch.cat([ctx, nz], dim=2), cond], dim=1)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16,
                                                     enabled=dev.type == "cuda"):
                    return model(inp, t, act=bits)[:, :, -T:].float()
            control = pred_with_noise(noisy2)
            rel = lambda a: float((a - base).norm().item() / max(1e-8, base.norm().item()))
            rows[split]["action_counterfactual"] = {
                "n": len(sel), "rel_zero": rel(zero), "rel_flip": rel(flip),
                "rel_noise_control": rel(control),
            }

    # action effect at pure noise (the actual sampler condition), shared eps
    pure = {}
    for split, ddir in (("val", "val"), ("test", "test")):
        ds = ds_for("train" if split == "val" else "test", ddir)
        wins = stratified_windows(ds, 16)
        if not wins:
            continue
        xs, acts = [], []
        for i, sw in wins:
            x, a = ds._window(i, sw)
            xs.append(x)
            acts.append(target_actions(a, C, T).long())
        X = torch.stack(xs).to(dev)
        A = torch.stack(acts).to(dev)
        ctx = X[:, :, :C]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16,
                                             enabled=dev.type == "cuda"):
            eps = torch.randn(1, 3, T, X.shape[-2], X.shape[-1], device=dev)
            eps = eps.expand(len(X), -1, -1, -1, -1)
            base = sample_chunk(model, ctx, steps=1, actions=A, eps=eps)
            zero = sample_chunk(model, ctx, steps=1, actions=torch.zeros_like(A), eps=eps)
            flip = sample_chunk(model, ctx, steps=1,
                               actions=torch.bitwise_xor(A, torch.tensor(3, device=dev)),
                               eps=eps)
        rel = lambda a: float((a - base).norm().item() / max(1e-8, base.norm().item()))
        pure[split] = {"n": len(wins), "rel_zero": rel(zero), "rel_flip": rel(flip)}
    rows["pure_noise_action"] = pure

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Gate evaluation", "", f"- checkpoint: `{args.ckpt}` (step {ck.get('step')})",
             f"- sampler steps: {args.steps}", ""]
    for split, r in rows.items():
        lines += [f"## {split} ({r['n']} windows)", "",
                  f"- repeat-last: MSE {r['repeat_mse']:.4f} / PSNR {r['repeat_psnr']:.2f} dB",
                  f"- model (8-step sample): MSE {r['model_mse']:.4f} / PSNR {r['model_psnr']:.2f} dB",
                  f"- per-frame PSNR h1/h2/h3/h4: {r['h1_psnr']:.2f} / {r['h2_psnr']:.2f} / "
                  f"{r['h3_psnr']:.2f} / {r['h4_psnr']:.2f}",
                  f"- x0 MSE per t: " + ", ".join(f"t={k}: {v:.4f}" for k, v in r["x0_mse_per_t"].items()),
                  f"- x0 MSE with zeroed context: " + ", ".join(
                      f"t={k}: {v:.4f}" for k, v in r["x0_mse_zero_context"].items()),
                  ""]
        ac = r.get("action_counterfactual")
        if ac:
            lines += [f"- action counterfactuals (n={ac['n']}): rel_effect zero="
                      f"{ac['rel_zero']:.4f}, flip={ac['rel_flip']:.4f}, noise-control="
                      f"{ac['rel_noise_control']:.4f}", ""]
    text = "\n".join(lines) + "\n"
    out.write_text(text)
    json.dump(rows, open(out.with_suffix(".json"), "w"), indent=1)
    print(text)


if __name__ == "__main__":
    main()
