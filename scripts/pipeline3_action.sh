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
log "checking frozen manifests + tracker positive control (certification)"
.venv/bin/python - <<'PY'
import json
from pathlib import Path
ok = True
for tag, path in (("train", "data/engine_bank/l1_branch_bank_v10_distinct.npz"),
                  ("fresh", "data/engine_bank/l1_branch_bank_fresh_v10_distinct.npz")):
    fp = Path(path + ".frozen.json")
    if not fp.exists():
        print(f"{tag}: MISSING frozen manifest -> UNEVALUATED")
        ok = False
        continue
    man = json.loads(fp.read_text())
    pc = man.get("positive_control", {})
    status = pc.get("status", "UNEVALUATED")
    print(f"{tag}: frozen manifest ok, positive control {status}, groups {man.get('n_groups')}")
    if status != "OK":
        print(f"{tag}: reason: {pc.get('reason','')}")
        ok = False
if not ok:
    Path("reports/action_gate_UNEVALUATED.txt").write_text(
        "ACTION GATE UNEVALUATED: bank footage did not pass the real-engine "
        "positive control / certification; skipping action A/B training\n")
    print("ACTION GATE UNEVALUATED: skipping action A/B training")
    raise SystemExit(3)
PY
rc=$?
if [ "$rc" = "3" ]; then
  log "action stage skipped (UNEVALUATED); continuing to downstream stages"
  echo PIPELINE3_DONE $(date)
  exit 0
elif [ "$rc" != "0" ]; then
  log "bank certification check crashed (rc=$rc)"
  exit 1
fi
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
  .venv/bin/python -m gamewm.scripts.quality_eval --ckpt "$ck" --chunks 25 --limit 12 \
    --render-clips-file reports/clips_short_12.json \
    --out reports/fixv2_quality_act5s_$arm.json
  .venv/bin/python -m gamewm.scripts.engine_bank score --bank "$TRAINBANK" --ckpt "$ck" --out reports/fixv2_engine_act5s_$arm.md
  .venv/bin/python -m gamewm.scripts.engine_bank score --bank "$FRESHBANK" --ckpt "$ck" --out reports/fixv2_engine_act5s_${arm}_fresh.md
  .venv/bin/python -m gamewm.scripts.rollout_eval --ckpt "$ck" --split val --chunks 25 --clips-file reports/clips_val_25.json --out reports/fixv2_rollout_act5s_${arm}_val25.json
  .venv/bin/python -m gamewm.scripts.rollout_eval --ckpt "$ck" --split val --chunks 15 --clips-file reports/clips_val_15.json --out reports/fixv2_rollout_act5s_${arm}_val15.json
done
.venv/bin/python - <<'PY'
import json
from gamewm.scripts.report_summary import lookup_band
for arm in ("gen","ctl"):
    q=json.load(open(f"reports/fixv2_quality_act5s_{arm}.json"))
    print(f"act5s_{arm}: PSNR {q['one_chunk']['psnr']:.2f} LPIPS {q['one_chunk']['lpips']:.3f} "
          f"mov_edge {(q['motion'].get('edge_l1') or 0):.4f}")
    for frame in ("rollout_act5s_%s_val25.json", "rollout_act5s_%s_val15.json"):
        path = "reports/fixv2_" + (frame % arm)
        try:
            agg = json.load(open(path))
        except Exception:
            print(f"  {frame}: MISSING -> UNEVALUATED"); continue
        for tag, key in (("3s", "val15"), ("5s", "val25")):
            if key not in frame:
                continue
            r = lookup_band(agg, tag)
            if not r["evaluated"]:
                print(f"  {tag}: UNEVALUATED (missing band)")
            else:
                print(f"  {tag}: free MSE {r['free_mse']:.4f} reset {r['reset_mse']:.4f} "
                      f"ratio {r['free_over_reset']:.2f} gain_ci {r['gain_ci']}")
    for tag in ("", "_fresh"):
        path = f"reports/fixv2_engine_act5s_{arm}{tag}.json"
        try:
            e=json.load(open(path))
        except Exception:
            print(f"  {tag or 'train'} bank: MISSING -> UNEVALUATED"); continue
        print(f"  {tag or 'train'} bank gate status: {e.get('gate_status','UNEVALUATED')}")
        if e.get("gate_status") == "EVALUATED":
            print(f"    LR {e['decision']['probes']['left_right']['accuracy']:.1%} "
                  f"JUMP {e['decision']['probes']['jump_noop']['accuracy']:.1%}")
        else:
            print(f"    reason: {e.get('reason','')}")
PY
echo PIPELINE3_DONE $(date)
