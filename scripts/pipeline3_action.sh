#!/bin/bash
set -euo pipefail
cd /home/andrepascoa/Documents/deepseek-harness/default-workspace/gamewm
log(){ echo "[$(date +%H:%M:%S)] $*"; }
log "pipeline3 (5s objective) waiting for seam pipeline"
while ! grep -q PIPELINE_DONE /tmp/pipeline_after_60k.log 2>/dev/null; do sleep 20; done
while pgrep -f "pipeline_after_60k.sh" >/dev/null 2>&1; do sleep 10; done
log "seam pipeline complete; building/auditing v10 banks"
bash /tmp/build_banks_v10.sh || log "bank build/audit nonzero (see /tmp/bankv10.log)"
TRAINBANK=data/engine_bank/l1_branch_bank_v10_distinct.npz
FRESHBANK=data/engine_bank/l1_branch_bank_fresh_v10_distinct.npz
[ -f "$TRAINBANK" ] || { log "missing $TRAINBANK"; exit 1; }
[ -f "$FRESHBANK" ] || { log "missing $FRESHBANK"; exit 1; }
.venv/bin/python - <<'PY'
import numpy as np
for tag, path in (("train", "data/engine_bank/l1_branch_bank_v10_distinct.npz"),
                  ("fresh", "data/engine_bank/l1_branch_bank_fresh_v10_distinct.npz")):
    z = np.load(path, allow_pickle=True)
    n = int(z["audit_eligible"][0]) if "audit_eligible" in z.files else int(len(z["ctx"]))
    print(f"{tag} distinct eligible states: {n}")
    if tag == "fresh" and n < 50:
        open("reports/engine_act_fresh_UNEVALUATED.txt", "w").write(
            f"fresh-bank gate UNEVALUATED: only {n} distinct non-overlapping states (<50)\n")
        print("WARNING: fresh-bank gate will be reported as UNEVALUATED")
PY
rm -rf data/ckpt/l1_act5s_gen data/ckpt/l1_act5s_ctl
log "action+5s gen (window 100, depth 20, action mix)"
.venv/bin/python -m gamewm.train --config configs/l1_act5s_gen.yaml --eval-every 1500 --ckpt-every 1000 --workers 8
log "action+5s ctl"
.venv/bin/python -m gamewm.train --config configs/l1_act5s_ctl.yaml --eval-every 1500 --ckpt-every 1000 --workers 8
log "evaluating action arms: render/action/stability (3s + 5s)"
for arm in gen ctl; do
  ck=data/ckpt/l1_act5s_$arm/ckpt_0015000.pt
  .venv/bin/python - <<PY
import torch
k=torch.load("$ck",map_location="cpu",weights_only=False); assert int(k["step"])==15000, k["step"]
print("verified $arm step 15000")
PY
  .venv/bin/python -m gamewm.scripts.quality_eval --ckpt "$ck" --chunks 25 --limit 12 --out reports/quality_act5s_$arm.json
  .venv/bin/python -m gamewm.scripts.engine_bank score --bank "$TRAINBANK" --ckpt "$ck" --out reports/engine_act5s_$arm.md
  .venv/bin/python -m gamewm.scripts.engine_bank score --bank "$FRESHBANK" --ckpt "$ck" --out reports/engine_act5s_${arm}_fresh.md
  .venv/bin/python -m gamewm.scripts.rollout_eval --ckpt "$ck" --split val --chunks 25 --clips-file reports/clips_val_25.json --out reports/rollout_act5s_${arm}_val25.json
  .venv/bin/python -m gamewm.scripts.rollout_eval --ckpt "$ck" --split val --chunks 15 --clips-file reports/clips_val_15.json --out reports/rollout_act5s_${arm}_val15.json
done
.venv/bin/python - <<'PY'
import json
for arm in ("gen","ctl"):
    q=json.load(open(f"reports/quality_act5s_{arm}.json"))
    r=json.load(open(f"reports/rollout_act5s_{arm}_val25.json"))["agg"]
    d=r["bands"]["drift"]; b=r["bands"]["h40_h60"]
    print(f"act5s_{arm}: PSNR {q['one_chunk']['psnr']:.2f} LPIPS {q['one_chunk']['lpips']:.3f} "
          f"mov_edge {(q['motion']['edge_l1'] or 0):.4f}")
    print(f"  5s free {d['free_mse']:.4f} reset {d['reset_mse']:.4f} ratio {d['free_over_reset']:.2f} "
          f"gain_ci {[round(x,4) for x in b['gain_ci']]}")
    for tag in ("", "_fresh"):
        try:
            e=json.load(open(f"reports/engine_act5s_{arm}{tag}.json"))
            print(f"  {tag or 'train'} bank: LR {e['lr_accuracy']:.1%} ({e['lr_states']}) "
                  f"JUMP {e['jump_accuracy']:.1%} ({e['jump_states']})")
        except Exception as ex: print("  bank",ex)
PY
echo PIPELINE3_DONE $(date)
