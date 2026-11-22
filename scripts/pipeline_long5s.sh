#!/bin/bash
set -euo pipefail
cd /home/andrepascoa/Documents/deepseek-harness/default-workspace/gamewm
log(){ echo "[$(date +%H:%M:%S)] $*"; }
log "pipeline-long waiting for PIPELINE3_DONE"
while ! grep -q PIPELINE3_DONE /tmp/pipeline3_action.log 2>/dev/null; do sleep 20; done
while pgrep -f "pipeline3_action.sh" >/dev/null 2>&1; do sleep 10; done
log "long-horizon continuation from THIS run's 60k EMA (window 100 = 5 s, depth 20)"
rm -rf data/ckpt/l1_long5s60k
.venv/bin/python -m gamewm.train --config configs/l1_long5s60k.yaml --eval-every 1500 --ckpt-every 1000 --workers 8
ck=data/ckpt/l1_long5s60k/ckpt_0015000.pt
.venv/bin/python - <<PY
import torch
k=torch.load("$ck",map_location="cpu",weights_only=False); assert int(k["step"])==15000, k["step"]
print("verified long5s step 15000")
PY
.venv/bin/python -m gamewm.scripts.quality_eval --ckpt "$ck" --chunks 25 --limit 12 --render-clips-file reports/clips_short_12.json --out reports/fixv2_quality_long5s_15k.json
.venv/bin/python -m gamewm.scripts.rollout_eval --ckpt "$ck" --split val --chunks 25 --clips-file reports/clips_val_25.json --out reports/fixv2_rollout_long5s_15k_val25.json
.venv/bin/python -m gamewm.scripts.rollout_eval --ckpt "$ck" --split val --chunks 15 --clips-file reports/clips_val_15.json --out reports/fixv2_rollout_long5s_15k_val15.json
.venv/bin/python -m gamewm.scripts.engine_bank score --bank data/engine_bank/l1_branch_bank.npz --ckpt "$ck" --out reports/fixv2_engine_long5s_15k.md
.venv/bin/python -m gamewm.scripts.report_summary \
  --rollout-3s reports/fixv2_rollout_long5s_15k_val15.json \
  --rollout-5s reports/fixv2_rollout_long5s_15k_val25.json \
  --out reports/fixv2_summary_long5s_15k.md
echo PIPELINE_LONG_DONE $(date)
