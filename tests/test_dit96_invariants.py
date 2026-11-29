"""Goal v6 instrumentation #2 and #1: causality and command transport must hold before training.

Causality: a future frame must not influence earlier outputs; a past frame must influence the target.
Transport: changing ONLY the outgoing action id must change the target output.
"""
import torch
from gamewm.models.dit96 import DiffForcingTransformer, FRAMES, HEIGHT, WIDTH, NUM_ACTIONS

torch.manual_seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = DiffForcingTransformer().to(dev).eval()

x = torch.randn(1, FRAMES, 3, HEIGHT, WIDTH, device=dev).clamp(-1, 1)
act = torch.tensor([[4, 4, 9, 9, 4]], device=dev)          # RIGHT, RIGHT, LEFT+ACT, LEFT+ACT, RIGHT
sigma = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.7]], device=dev)

with torch.no_grad():
    base = m.denoise(x, sigma, act)

def delta(a, b):
    return float((a - b).abs().max())

ok = True
# 1. perturb FUTURE frame 4 -> frames 0..3 must be identical
x2 = x.clone(); x2[:, 4] += 0.5
with torch.no_grad(): out2 = m.denoise(x2, sigma, act)
d_past = delta(out2[:, :4], base[:, :4])
print("future->past leak  max|delta| %.3e  %s" % (d_past, "PASS" if d_past < 1e-5 else "FAIL"))
ok &= d_past < 1e-5

# 2. perturb PAST frame 0 -> target frame 4 must change
x3 = x.clone(); x3[:, 0] += 0.5
with torch.no_grad(): out3 = m.denoise(x3, sigma, act)
d_tgt = delta(out3[:, 4], base[:, 4])
print("past->target      max|delta| %.3e  %s" % (d_tgt, "PASS" if d_tgt > 1e-3 else "FAIL"))
ok &= d_tgt > 1e-3

# 3. transport: change ONLY the outgoing action id 4 (RIGHT -> LEFT) -> target must change
act2 = act.clone(); act2[:, 4] = 5
with torch.no_grad(): out4 = m.denoise(x, sigma, act2)
d_act = delta(out4[:, 4], base[:, 4])
d_act_past = delta(out4[:, :4], base[:, :4])
print("command->target   max|delta| %.3e  %s" % (d_act, "PASS" if d_act > 1e-3 else "FAIL"))
print("command->past     max|delta| %.3e  %s" % (d_act_past, "PASS" if d_act_past < 1e-5 else "FAIL"))
ok &= d_act > 1e-3 and d_act_past < 1e-5

# 4. sigma=0 frames must reproduce the EDM skip path exactly (deployment context is clean)
sig0 = torch.full((1, FRAMES), 0.002, device=dev)
with torch.no_grad():
    out5 = m.denoise(x, sig0, act)
print("clean-sigma skip  max|x-D| %.3e (expected small: sigma_min) " % delta(out5, x))
print("\nALL INVARIANTS:", "PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
