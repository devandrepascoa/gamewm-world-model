"""Goal v6 throughput gate: measure seconds per OPTIMIZER UPDATE all-in on the 3060.

Budget: 500k updates must fit 5 days => <= 0.864 s/update. This measures
  2 micro-passes of 4 windows (effective batch 8), bf16 autocast, AdamW step, EMA update
and reports peak reserved VRAM plus the projected wall clock.
"""
import time
import torch
from gamewm.models.dit96 import DiffForcingTransformer, FRAMES, HEIGHT, WIDTH, NUM_ACTIONS, df_batch_loss

dev = "cuda"
torch.manual_seed(0)
m = DiffForcingTransformer().to(dev)
ema = DiffForcingTransformer().to(dev)
ema.load_state_dict(m.state_dict())
for p in ema.parameters():
    p.requires_grad_(False)
opt = torch.optim.AdamW(m.parameters(), lr=2e-4, weight_decay=0.01)
MICRO, ACCUM = 4, 2
x = torch.randn(MICRO, FRAMES, 3, HEIGHT, WIDTH, device=dev).clamp(-1, 1)
act = torch.randint(0, NUM_ACTIONS, (MICRO, FRAMES), device=dev)

def one_update():
    opt.zero_grad(set_to_none=True)
    tot = 0.0
    for _ in range(ACCUM):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _info = df_batch_loss(m, x, act)
        (loss / ACCUM).backward()
        tot += float(loss)
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), m.parameters()):
            pe.mul_(0.999).add_(pm.detach(), alpha=0.001)
    return tot / ACCUM

for _ in range(5):
    one_update()
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
N = 40
for _ in range(N):
    one_update()
torch.cuda.synchronize()
dt = (time.time() - t0) / N
peak = torch.cuda.max_memory_reserved() / 2**20
params = sum(p.numel() for p in m.parameters()) / 1e6
hours500 = dt * 500_000 / 3600
print("params %.3f M | micro %d x accum %d | peak reserved %.0f MiB" % (params, MICRO, ACCUM, peak))
print("s/update %.4f  (limit 0.864 for 5 days)" % dt)
print("projected 500k: %.1f h training  => %s" % (hours500, "FITS 5 days" if dt <= 0.864 else "DOES NOT FIT"))
for days in (3, 4, 5):
    cap = int(days * 0.9 * 3600 / dt)
    print("  %d days at 10%% eval reserve -> %d updates" % (days, cap))
