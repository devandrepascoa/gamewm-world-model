#!/bin/bash
set -euo pipefail
cd /home/andrepascoa/Documents/deepseek-harness/default-workspace/gamewm
log(){ echo "[$(date +%H:%M:%S)] $*"; }
log "pipeline2 waiting for PIPELINE_DONE"
while ! grep -q PIPELINE_DONE /tmp/pipeline_after_60k.log 2>/dev/null; do sleep 20; done
while pgrep -f "pipeline_after_60k.sh" >/dev/null 2>&1; do sleep 10; done
log "seam pipeline done; pinning batch16 EMAs + starting batch16"
rm -rf data/ckpt/l1_clean60k_b16
mkdir -p data/ckpt/l1_clean60k_b16_keep
( while [ ! -f data/ckpt/l1_clean60k_b16/final.pt ]; do
    for s in 015000 030000; do
      if [ -f data/ckpt/l1_clean60k_b16/ckpt_${s}.pt ] && [ ! -f data/ckpt/l1_clean60k_b16_keep/ckpt_${s}.pt ]; then
        cp -f data/ckpt/l1_clean60k_b16/ckpt_${s}.pt data/ckpt/l1_clean60k_b16_keep/ckpt_${s}.pt
        echo "pinned $s $(date)" >> data/ckpt/l1_clean60k_b16_keep/PINNED
      fi
    done
    sleep 15
  done ) &
.venv/bin/python -m gamewm.train --config configs/l1_clean60k_b16.yaml --eval-every 2500 --ckpt-every 1000 --workers 8
C=data/ckpt/l1_clean60k_b16
for s in 015000 030000; do
  ck=$C/ckpt_0${s}.pt
  .venv/bin/python - <<PY
import torch
k=torch.load("$ck",map_location="cpu",weights_only=False); assert int(k["step"])==int("$s"), k["step"]
print("verified step $s")
PY
  .venv/bin/python -m gamewm.scripts.quality_eval --ckpt "$ck" --chunks 25 --limit 12 --out reports/quality_b16_${s}.json
  .venv/bin/python -m gamewm.scripts.engine_bank score --bank data/engine_bank/l1_branch_bank.npz --ckpt "$ck" --out reports/engine_b16_${s}.md
  .venv/bin/python -m gamewm.scripts.rollout_eval --ckpt "$ck" --split val --chunks 15 --clips-file reports/clips_val_15.json --out reports/rollout_b16_${s}_val15.json
done
.venv/bin/python - <<'PY'
import csv, json, statistics
def thr(path, start=3000):
    rows=[r for r in csv.DictReader(open(path)) if int(r["step"])>=start and r["s_per_step"]]
    sp=[float(r["s_per_step"]) for r in rows]
    return (len(sp), sum(sp)/len(sp) if sp else 0)
for tag,p,b in (("b8_60k","data/ckpt/l1_clean60k/log.csv",8),("b16_30k","data/ckpt/l1_clean60k_b16/log.csv",16)):
    n,sp=thr(p)
    if sp: print(f"{tag}: {n} logged steps after 3000, mean {sp:.4f}s/step -> {b/sp:.2f} examples/s")
def summ(tag,q,e,r):
    q=json.load(open(q)); e=json.load(open(e)); r=json.load(open(r))["agg"]; d=r["bands"]["drift"]; b=r["bands"]["h40_h60"]
    print(f"{tag}: PSNR {q['one_chunk']['psnr']:.2f} SSIM {q['one_chunk']['ssim']:.3f} LPIPS {q['one_chunk']['lpips']:.3f} "
          f"mov_edge {q['motion']['edge_l1']:.4f} | LR {e['lr_accuracy']:.1%} JUMP {e['jump_accuracy']:.1%} "
          f"| free {d['free_mse']:.4f} reset {d['reset_mse']:.4f} ratio {d['free_over_reset']:.2f} gain {b['gain_ci'][0]:+.4f}")
for tag,q,e,r in (("b16_15k","reports/quality_b16_015000.json","reports/engine_b16_015000.json","reports/rollout_b16_015000_val15.json"),
                  ("b16_30k","reports/quality_b16_030000.json","reports/engine_b16_030000.json","reports/rollout_b16_030000_val15.json")):
    try: summ(tag,q,e,r)
    except Exception as ex: print(tag,"summary error",ex)
PY
echo PIPELINE2_DONE $(date)
