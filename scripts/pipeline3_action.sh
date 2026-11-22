#!/bin/bash
set -euo pipefail
cd /home/andrepascoa/Documents/deepseek-harness/default-workspace/gamewm
log(){ echo "[$(date +%H:%M:%S)] $*"; }
log "pipeline3 waiting for seam pipeline"
while ! grep -q PIPELINE_DONE /tmp/pipeline_after_60k.log 2>/dev/null; do sleep 20; done
while pgrep -f "pipeline_after_60k.sh" >/dev/null 2>&1; do sleep 10; done
log "seam pipeline complete; building diverse v10 banks"
bash /tmp/build_banks_v10.sh || log "bank build/audit returned nonzero (see log)"
TRAINBANK=data/engine_bank/l1_branch_bank_v10_distinct.npz
FRESHBANK=data/engine_bank/l1_branch_bank_fresh_v10_distinct.npz
if [ ! -f "$TRAINBANK" ]; then log "missing $TRAINBANK"; exit 1; fi
if [ ! -f "$FRESHBANK" ]; then log "missing $FRESHBANK"; exit 1; fi
log "bank audit eligibility (fresh bank must have >=50 distinct non-overlapping states)"
.venv/bin/python - <<'PY'
import numpy as np
for tag, path in (("train","data/engine_bank/l1_branch_bank_v10_distinct.npz"),
                  ("fresh","data/engine_bank/l1_branch_bank_fresh_v10_distinct.npz")):
    z = np.load(path, allow_pickle=True)
    n = int(z["audit_eligible"][0]) if "audit_eligible" in z.files else int(len(z["ctx"]))
    print(f"{tag} distinct eligible states: {n}")
    if tag == "fresh" and n < 50:
        open("reports/engine_act_fresh_UNEVALUATED.txt","w").write(
            f"fresh-bank gate UNEVALUATED: only {n} distinct non-overlapping states (<50)\n")
        print("WARNING: fresh-bank gate will be reported as UNEVALUATED")
PY
log "action gen (bank $TRAINBANK)"
rm -rf data/ckpt/l1_act_gen data/ckpt/l1_act_ctl
.venv/bin/python -m gamewm.train --config configs/l1_act_gen.yaml --eval-every 1500 --ckpt-every 1000 --workers 8
log "action ctl"
.venv/bin/python -m gamewm.train --config configs/l1_act_ctl.yaml --eval-every 1500 --ckpt-every 1000 --workers 8
log "action evals on fixed-step 15k: original bank + fresh bank"
for arm in gen ctl; do
  ck=data/ckpt/l1_act_$arm/ckpt_015000.pt
  .venv/bin/python - <<PY
import torch
k=torch.load("$ck",map_location="cpu",weights_only=False); assert int(k["step"])==15000, k["step"]
print("verified $arm step 15000")
PY
  .venv/bin/python -m gamewm.scripts.quality_eval --ckpt "$ck" --chunks 25 --limit 12 --out reports/quality_act_$arm.json
  .venv/bin/python -m gamewm.scripts.engine_bank score --bank "$TRAINBANK" --ckpt "$ck" --out reports/engine_act_$arm.md
  .venv/bin/python -m gamewm.scripts.engine_bank score --bank "$FRESHBANK" --ckpt "$ck" --out reports/engine_act_${arm}_fresh.md
  .venv/bin/python -m gamewm.scripts.rollout_eval --ckpt "$ck" --split val --chunks 15 --clips-file reports/clips_val_15.json --out reports/rollout_act_${arm}_val15.json
done
.venv/bin/python - <<'PY'
import json, statistics as st
def heldout(path):
    d=json.load(open(path)); rows=[r for r in d["rows"] if int(r["id"])>=48]
    lr=[r for r in rows if r["eligible_lr"]]; jp=[r for r in rows if r["eligible_jump"]]
    print(f"{path}: heldout {len(rows)} | LR ok {sum(1 for r in lr if r['lr_correct'])}/{len(lr)} "
          f"| JUMP ok {sum(1 for r in jp if r['jump_correct'])}/{len(jp)}")
for arm in ("gen","ctl"):
    print(f"--- act_{arm}")
    heldout(f"reports/engine_act_{arm}.json")
    for tag in ("fresh",):
        try:
            d=json.load(open(f"reports/engine_act_{arm}_{tag}.json"))
            print(f"  {tag}: LR {d['lr_accuracy']:.1%} ({d['lr_states']} states) JUMP {d['jump_accuracy']:.1%} "
                  f"({d['jump_states']} states) gates={d['gates']}")
        except Exception as e: print("  fresh missing", e)
    q=json.load(open(f"reports/quality_act_{arm}.json")); r=json.load(open(f"reports/rollout_act_{arm}_val15.json"))["agg"]
    d=r["bands"]["drift"]
    print(f"  PSNR {q['one_chunk']['psnr']:.2f} LPIPS {q['one_chunk']['lpips']:.3f} "
          f"mov_edge {(q['motion']['edge_l1'] or 0):.4f} free {d['free_mse']:.4f} ratio {d['free_over_reset']:.2f}")
PY
echo PIPELINE3_DONE $(date)
