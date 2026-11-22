#!/bin/bash
set -euo pipefail
cd /home/andrepascoa/Documents/deepseek-harness/default-workspace/gamewm
log(){ echo "[$(date +%H:%M:%S)] $*"; }
log "pipeline3 waiting for seam pipeline"
while ! grep -q PIPELINE_DONE /tmp/pipeline_after_60k.log 2>/dev/null; do sleep 20; done
while pgrep -f "pipeline_after_60k.sh" >/dev/null 2>&1; do sleep 10; done
log "seam pipeline complete; action gen"
rm -rf data/ckpt/l1_act_gen data/ckpt/l1_act_ctl
.venv/bin/python -m gamewm.train --config configs/l1_act_gen.yaml --eval-every 1500 --ckpt-every 1000 --workers 8
log "action ctl"
.venv/bin/python -m gamewm.train --config configs/l1_act_ctl.yaml --eval-every 1500 --ckpt-every 1000 --workers 8
log "action evals on fixed-step 15k"
for arm in gen ctl; do
  ck=data/ckpt/l1_act_$arm/ckpt_015000.pt
  .venv/bin/python - <<PY
import torch
k=torch.load("$ck",map_location="cpu",weights_only=False); assert int(k["step"])==15000, k["step"]
print("verified $arm step 15000")
PY
  .venv/bin/python -m gamewm.scripts.quality_eval --ckpt "$ck" --chunks 25 --limit 12 --out reports/quality_act_$arm.json
  .venv/bin/python -m gamewm.scripts.engine_bank score --bank data/engine_bank/l1_branch_bank.npz --ckpt "$ck" --out reports/engine_act_$arm.md
  .venv/bin/python -m gamewm.scripts.rollout_eval --ckpt "$ck" --split val --chunks 15 --clips-file reports/clips_val_15.json --out reports/rollout_act_${arm}_val15.json
done
.venv/bin/python - <<'PY'
import json, statistics as st
def heldout(path):
    d=json.load(open(path)); rows=[r for r in d["rows"] if int(r["id"])>=48]
    def mean(k): 
        xs=[r[k] for r in rows if isinstance(r.get(k),(int,float))]
        return st.mean(xs) if xs else float("nan")
    lr=[r for r in rows if r["eligible_lr"]]
    jp=[r for r in rows if r["eligible_jump"]]
    lr_ok=sum(1 for r in lr if r["lr_correct"]); jp_ok=sum(1 for r in jp if r["jump_correct"])
    print(f"{path}: heldout states {len(rows)} | LR {lr_ok}/{len(lr)} | JUMP {jp_ok}/{len(jp)} | "
          f"model dx L {mean('model_dx_left'):.2f} R {mean('model_dx_right'):.2f} "
          f"J {mean('model_jump'):.2f} N {mean('model_noop'):.2f} | "
          f"expected L {mean('exp_left_px'):.1f} R {mean('exp_right_px'):.1f}")
for arm in ("gen","ctl"):
    heldout(f"reports/engine_act_{arm}.json")
    q=json.load(open(f"reports/quality_act_{arm}.json")); r=json.load(open(f"reports/rollout_act_{arm}_val15.json"))["agg"]
    d=r["bands"]["drift"]
    print(f"act_{arm}: PSNR {q['one_chunk']['psnr']:.2f} LPIPS {q['one_chunk']['lpips']:.3f} "
          f"mov_edge {(q['motion']['edge_l1'] or 0):.4f} | free {d['free_mse']:.4f} reset {d['reset_mse']:.4f} "
          f"ratio {d['free_over_reset']:.2f}")
PY
log "fresh held-out bank (60 states, disjoint prefixes) + action-arm scoring"
if [ ! -f data/engine_bank/l1_branch_bank_fresh.npz ]; then
  .venv/bin/python -m gamewm.scripts.engine_bank build --states 60 --workers 12 \
    --prefix-start 100 --out data/engine_bank/l1_branch_bank_fresh.npz
fi
for arm in gen ctl; do
  .venv/bin/python -m gamewm.scripts.engine_bank score \
    --bank data/engine_bank/l1_branch_bank_fresh.npz \
    --ckpt data/ckpt/l1_act_$arm/ckpt_015000.pt \
    --out reports/engine_act_${arm}_fresh.md
done
.venv/bin/python - <<'PY'
import json
for arm in ("gen","ctl"):
    for tag,path in (("bank","reports/engine_act_%s.json"),("fresh","reports/engine_act_%s_fresh.json")):
        try:
            d=json.load(open(path%arm))
        except Exception as e:
            print(arm,tag,"missing",e); continue
        print(f"{arm} {tag}: LR {d['lr_accuracy']:.1%} ({d['lr_states']} states) "
              f"JUMP {d['jump_accuracy']:.1%} ({d['jump_states']} states) "
              f"gates={d['gates']}")
PY
echo PIPELINE3_DONE $(date)
