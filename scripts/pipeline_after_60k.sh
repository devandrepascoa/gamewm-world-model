#!/bin/bash
set -euo pipefail
cd /home/andrepascoa/Documents/deepseek-harness/default-workspace/gamewm
log(){ echo "[$(date +%H:%M:%S)] $*"; }
echo "=== pipeline wait $(date) ==="
while [ ! -f data/ckpt/l1_clean60k/final.pt ]; do sleep 20; done
while pgrep -f "l1_clean60k" >/dev/null 2>&1; do sleep 10; done
log "clean60k process exited"
.venv/bin/python - <<'PY'
import torch, sys
k=torch.load("data/ckpt/l1_clean60k_keep30k/ckpt_0030000.pt",map_location="cpu",weights_only=False)
assert int(k["step"])==30000, k["step"]
f=torch.load("data/ckpt/l1_clean60k/final.pt",map_location="cpu",weights_only=False)
assert int(f["step"])==60000, f["step"]
print("verified pinned steps 30000 and 60000")
PY
C=data/ckpt/l1_clean60k
K=data/ckpt/l1_clean60k_keep30k/ckpt_0030000.pt
log "eval 30k"; .venv/bin/python -m gamewm.scripts.quality_eval --ckpt "$K" --chunks 25 --limit 12 --render-clips-file reports/clips_short_12.json --out reports/quality_clean_30k.json
.venv/bin/python -m gamewm.scripts.engine_bank score --bank data/engine_bank/l1_branch_bank.npz --ckpt "$K" --out reports/engine_clean_30k.md
.venv/bin/python -m gamewm.scripts.rollout_eval --ckpt "$K" --split val --chunks 15 --clips-file reports/clips_val_15.json --out reports/rollout_clean_30k_val15.json
log "eval 60k"; .venv/bin/python -m gamewm.scripts.quality_eval --ckpt "$C/final.pt" --chunks 25 --limit 12 --render-clips-file reports/clips_short_12.json --out reports/quality_clean_60k.json
.venv/bin/python -m gamewm.scripts.engine_bank score --bank data/engine_bank/l1_branch_bank.npz --ckpt "$C/final.pt" --out reports/engine_clean_60k.md
.venv/bin/python -m gamewm.scripts.rollout_eval --ckpt "$C/final.pt" --split val --chunks 15 --clips-file reports/clips_val_15.json --out reports/rollout_clean_60k_val15.json
log "baseline evals done; seam postconv"
.venv/bin/python -m gamewm.train --config configs/l1_seam_postconv.yaml --eval-every 1500 --ckpt-every 1000 --workers 8
log "seam noconv"
.venv/bin/python -m gamewm.train --config configs/l1_seam_noconv.yaml --eval-every 1500 --ckpt-every 1000 --workers 8
log "seam evals"
for arm in postconv noconv; do
  ck=data/ckpt/l1_seam_$arm/ckpt_0015000.pt
  .venv/bin/python - <<PY
import torch
k=torch.load("$ck",map_location="cpu",weights_only=False); assert int(k["step"])==15000, k["step"]
PY
  .venv/bin/python -m gamewm.scripts.quality_eval --ckpt "$ck" --chunks 25 --limit 12 --render-clips-file reports/clips_short_12.json --out reports/quality_seam_$arm.json
  .venv/bin/python -m gamewm.scripts.engine_bank score --bank data/engine_bank/l1_branch_bank.npz --ckpt "$ck" --out reports/engine_seam_$arm.md
  .venv/bin/python -m gamewm.scripts.rollout_eval --ckpt "$ck" --split val --chunks 15 --clips-file reports/clips_val_15.json --out reports/rollout_seam_${arm}_val15.json
done
.venv/bin/python - <<'PY'
import json
def summ(tag, q, e, r):
    q=json.load(open(q)); e=json.load(open(e)); r=json.load(open(r))["agg"]
    d=r["bands"]["drift"]; b=r["bands"]["h40_h60"]
    print(f"{tag}: h1-4 PSNR {q['one_chunk']['psnr']:.2f} SSIM {q['one_chunk']['ssim']:.3f} "
          f"LPIPS {q['one_chunk']['lpips']:.3f} edge {q['one_chunk']['edge_l1']:.4f} "
          f"mov_edge {q['motion']['edge_l1']:.4f} | engine LR {e['lr_accuracy']:.1%} JUMP {e['jump_accuracy']:.1%} "
          f"| late free {d['free_mse']:.4f} reset {d['reset_mse']:.4f} ratio {d['free_over_reset']:.2f} "
          f"gain_ci {b['gain_ci'][0]:+.4f}")
for tag,q,e,r in (("clean30k","reports/quality_clean_30k.json","reports/engine_clean_30k.json","reports/rollout_clean_30k_val15.json"),
                  ("clean60k","reports/quality_clean_60k.json","reports/engine_clean_60k.json","reports/rollout_clean_60k_val15.json"),
                  ("seam_post","reports/quality_seam_postconv.json","reports/engine_seam_postconv.json","reports/rollout_seam_postconv_val15.json"),
                  ("seam_noconv","reports/quality_seam_noconv.json","reports/engine_seam_noconv.json","reports/rollout_seam_noconv_val15.json")):
    try: summ(tag,q,e,r)
    except Exception as ex: print(tag,"summary error",ex)
PY
echo PIPELINE_DONE $(date)
