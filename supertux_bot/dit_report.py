"""Score a dit96 checkpoint on BOTH render protocols plus the motion probe.

val_psnr (sample)   : 3-step Euler from pure noise -> deployment-like, hard
val_psnr (denoise)  : single-step denoise from a noisy copy of the target at the parent's sigmas
                      (0.05, 0.2, 0.5, 1.0) -> the protocol the 34.93 dB floor was measured with
probe               : pan error, matched-GT MSE vs the last-frame-copy baseline, seams, success
"""
import sys, math, numpy as np, torch
from gamewm.data.native96 import Native96
from gamewm.models.dit96 import DiffForcingTransformer, SIGMA_MIN
from gamewm.models.loader96 import DitSampler
from gamewm.eval.probe96 import collect, probe, summary

ck_path, root = sys.argv[1], sys.argv[2]
dev = "cuda"
ck = torch.load(ck_path, map_location=dev)
m = DiffForcingTransformer().to(dev)
m.load_state_dict({k: v.to(dev) for k, v in ck["ema"].items()}); m.eval()
print("checkpoint step", ck.get("step"), "| params %.3f M" % (sum(p.numel() for p in m.parameters()) / 1e6))

SIGMAS = (0.05, 0.2, 0.5, 1.0)
def to_u8(x):
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).cpu().numpy()
def psnr_u8(a, b):
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 99.0 if mse < 1e-9 else 10 * math.log10(255.0 ** 2 / mse)

sampler = DitSampler(m)
for split, which, use_val in (("train", "valid_val", True), ("test", "train", False)):
    ds = Native96(split, which, root=root)
    rng = np.random.default_rng(5)
    w = ds.sample(16, rng, seq_targets=1, val=use_val)
    obs = torch.from_numpy(np.ascontiguousarray(w.obs)).to(dev)
    tgt = torch.from_numpy(np.ascontiguousarray(w.targets[:, 0])).to(dev)
    act5 = torch.from_numpy(w.act).to(dev)
    with torch.no_grad():
        out = sampler.next(obs, act5, noise_seed=4242)
    sp = psnr_u8(to_u8(out), to_u8(tgt))
    vals = []
    for sig in SIGMAS:
        s = torch.cat([torch.full((obs.shape[0], 4), SIGMA_MIN, device=dev),
                       torch.full((obs.shape[0], 1), sig, device=dev)], dim=1)
        xn = tgt + torch.randn_like(tgt) * sig
        full = torch.cat([obs, xn.unsqueeze(1)], dim=1)
        with torch.no_grad():
            d = m.denoise(full, s, act5)[:, -1]
        mse = float(((d.clamp(-1, 1) - tgt) ** 2).mean())
        vals.append(10 * math.log10(4.0 / max(mse, 1e-12)))
    copy_psnr = psnr_u8(to_u8(obs[:, -1]), to_u8(tgt))
    print("%-5s sample %.2f dB | denoise %.2f dB (parent protocol) | copy baseline %.2f dB"
          % (split, sp, sum(vals) / len(vals), copy_psnr))

clips = collect(sys.argv[3], "stand_right", 32, 2) + collect(sys.argv[4], "reversal", 32, 2)
rows = probe(sampler, clips, steps=32)
sm = summary(rows)
print("probe n=%d pan_err %+.2f pan_model %+.2f pan_gt %+.2f | mse %.0f vs copy %.0f | seams %.2f | success %.2f"
      % (sm["n"], sm["pan_err_med"], sm["pan_model_med"], sm["pan_gt_med"], sm["mse_model_med"],
         sm["mse_copy_med"], sm["boundary_med"], sm["success_rate"]))
