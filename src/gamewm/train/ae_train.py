"""Train the 96x64 autoencoder and qualify it against the 35 dB rendering target."""
from __future__ import annotations
import argparse, math, time
from pathlib import Path
import numpy as np, torch
from gamewm.data.native96 import Native96
from gamewm.models.ae96 import AutoEncoder, ae_loss

def psnr(a, b, peak=2.0):
    mse = float(((a - b) ** 2).mean())
    return 10 * math.log10(peak ** 2 / max(mse, 1e-12))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--out", default="data/ckpt/ae96")
    ap.add_argument("--max-step-sec", type=float, default=0.16)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    ds = Native96("train", "train", root=Path.cwd())
    vds = Native96("train", "valid_val", root=Path.cwd())
    m = AutoEncoder().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.01)
    rng = np.random.default_rng(0)
    met = out / "metrics.csv"
    if not met.exists():
        met.write_text("step,loss,recon_psnr,s_per_step\n")
    print("[ae] params %.2f M" % (sum(p.numel() for p in m.parameters()) / 1e6), flush=True)
    t0 = time.time()
    for step in range(a.steps):
        step_t0 = time.time()
        w = ds.sample(max(1, a.batch // 5), rng, seq_targets=1)
        frames = np.concatenate([w.obs, w.targets], axis=1)          # (B,5,3,H,W)
        x = torch.from_numpy(np.ascontiguousarray(frames)).to(dev).float().reshape(-1, 3, 64, 96)
        recon = m(x)
        loss, info = ae_loss(recon, x)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if step % 250 == 0:
            _p = psnr(recon.detach(), x)
            print("[ae] step %d loss %.4f psnr %.2f dB" % (step, float(loss), _p), flush=True)
            with met.open("a") as fh:
                fh.write("%d,%.5f,%.3f,%.4f\n" % (step, float(loss), _p, time.time() - step_t0))
        if step % 2000 == 0 and step:
            torch.save({"model": m.state_dict(), "step": step}, out / "last.pt")
        # thermal duty cycle: the tokenizer is small and pinned the GPU at 86 C without this
        if a.max_step_sec > 0:
            spent = time.time() - step_t0
            if spent < a.max_step_sec:
                time.sleep(a.max_step_sec - spent)
    # calibrate latent statistics on a val batch, then save
    with torch.no_grad():
        vs = []
        for _ in range(4):
            clip = vds.sample(16, rng, seq_targets=1, val=True)
            x = torch.from_numpy(np.ascontiguousarray(clip.targets[:, 0])).to(dev).float()
            vs.append(m.enc(x))
        z = torch.cat(vs)
        m.lat_mu.copy_(z.mean(dim=(0, 2, 3), keepdim=True))
        m.lat_sd.copy_(z.std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-4))
        # qualification on held-out windows
        clip = vds.sample(32, rng, seq_targets=1, val=True)
        x = torch.from_numpy(np.ascontiguousarray(clip.targets[:, 0])).to(dev).float()
        rec = m(x)
        print("[ae] QUALIFY recon %.2f dB | latent %s | %.2f h elapsed"
              % (psnr(rec, x), tuple(m.encode(x).shape[1:]), (time.time() - t0) / 3600), flush=True)
        # encode/decode latency
        torch.cuda.synchronize(); t = time.time()
        for _ in range(20):
            _ = m(x[:8])
        torch.cuda.synchronize()
        print("[ae] batch-8 encode+decode %.1f ms" % ((time.time() - t) / 20 * 1000), flush=True)
    torch.save({"model": m.state_dict(), "step": a.steps}, out / "final.pt")
    print("[ae] done", flush=True)

if __name__ == "__main__":
    main()
