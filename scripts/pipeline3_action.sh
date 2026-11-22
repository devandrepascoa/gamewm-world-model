#!/bin/bash
set -euo pipefail
cd /home/andrepascoa/Documents/deepseek-harness/default-workspace/gamewm
log(){ echo "[$(date +%H:%M:%S)] $*"; }
finish(){ echo PIPELINE3_DONE $(date); }
trap finish EXIT
log "pipeline3 (5s objective) waiting for seam pipeline"
while ! grep -q PIPELINE_DONE /tmp/pipeline_after_60k.log 2>/dev/null; do sleep 20; done
while pgrep -f "pipeline_after_60k.sh" >/dev/null 2>&1; do sleep 10; done
log "seam pipeline complete; building/auditing v10 banks"
if ! bash /tmp/build_banks_v10.sh; then
  log "bank build FAILED (explicit); action stage cannot run"
  echo "ACTION GATE UNEVALUATED: bank build failed" > reports/action_gate_UNEVALUATED.txt
  exit 1
fi
TRAINBANK=data/engine_bank/l1_branch_bank_v10_distinct.npz
FRESHBANK=data/engine_bank/l1_branch_bank_fresh_v10_distinct.npz
log "verifying frozen manifests (SHA + positive-control status) before scoring"
set +e
.venv/bin/python - <<'PY'
import hashlib, json, sys
from pathlib import Path
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
problems = []
for tag, path in (("train", "data/engine_bank/l1_branch_bank_v10_distinct.npz"),
                  ("fresh", "data/engine_bank/l1_branch_bank_fresh_v10_distinct.npz")):
    p = Path(path)
    if not p.exists():
        problems.append(f"{tag}: bank missing"); continue
    fp = Path(path + ".frozen.json")
    if not fp.exists():
        problems.append(f"{tag}: missing frozen manifest"); continue
    man = json.loads(fp.read_text())
    if man.get("sha256") != sha(p):
        problems.append(f"{tag}: manifest SHA mismatch")
    pc = man.get("positive_control", {}).get("status", "UNEVALUATED")
    if pc != "OK":
        problems.append(f"{tag}: positive control {pc}")
    if int(man.get("n_groups", 0)) < 50:
        problems.append(f"{tag}: only {man.get('n_groups', 0)} distinct groups (<50)")
if problems:
    print("UNEVALUATED: " + "; ".join(problems), file=sys.stderr)
    Path("reports/action_gate_UNEVALUATED.txt").write_text(
        "ACTION GATE UNEVALUATED: " + "; ".join(problems) + "\n")
    sys.exit(3)
print("manifests verified: sha + positive control OK")
PY
rc=$?
set -e
if [ "$rc" = "3" ]; then
  log "action gate UNEVALUATED; skipping action training"
  exit 0
elif [ "$rc" != "0" ]; then
  log "manifest verification crashed (rc=$rc)"
  exit 1
fi
rm -rf data/ckpt/l1_act5s_gen data/ckpt/l1_act5s_ctl
log "action+5s gen"
.venv/bin/python -m gamewm.train --config configs/l1_act5s_gen.yaml --eval-every 1500 --ckpt-every 1000 --workers 8
log "action+5s ctl"
.venv/bin/python -m gamewm.train --config configs/l1_act5s_ctl.yaml --eval-every 1500 --ckpt-every 1000 --workers 8
log "evaluating action arms (fixv2 report paths)"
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
  .venv/bin/python -m gamewm.scripts.engine_bank score --bank "$FRESHBANK" --ckpt "$ck" \
    --out reports/fixv2_engine_act5s_${arm}_fresh.md
  .venv/bin/python -m gamewm.scripts.engine_bank score --bank "$TRAINBANK" --ckpt "$ck" \
    --out reports/fixv2_engine_act5s_${arm}_trainbank_DIAGNOSTIC.md
  .venv/bin/python -m gamewm.scripts.rollout_eval --ckpt "$ck" --split val --chunks 25 \
    --clips-file reports/clips_val_25.json --out reports/fixv2_rollout_act5s_${arm}_val25.json
  .venv/bin/python -m gamewm.scripts.rollout_eval --ckpt "$ck" --split val --chunks 15 \
    --clips-file reports/clips_val_15.json --out reports/fixv2_rollout_act5s_${arm}_val15.json
done
.venv/bin/python - <<'PY'
import json
from gamewm.scripts.report_summary import lookup_band
for arm in ("gen","ctl"):
    q=json.load(open(f"reports/fixv2_quality_act5s_{arm}.json"))
    print(f"act5s_{arm}: PSNR {q['one_chunk']['psnr']:.2f} LPIPS {q['one_chunk']['lpips']:.3f} "
          f"mov_edge {(q['motion'].get('edge_l1') or 0):.4f}")
    for tag, path in (("5s", f"reports/fixv2_rollout_act5s_{arm}_val25.json"),
                      ("3s", f"reports/fixv2_rollout_act5s_{arm}_val15.json")):
        try:
            agg = json.load(open(path))["agg"]
        except Exception:
            print(f"  {tag}: UNEVALUATED (missing {path})"); continue
        r = lookup_band(agg, tag)
        if not r["evaluated"]:
            print(f"  {tag}: UNEVALUATED (band missing)")
        else:
            print(f"  {tag}: free MSE {r['free_mse']:.4f} reset {r['reset_mse']:.4f} "
                  f"ratio {r['free_over_reset']:.2f} gain_ci {r['gain_ci']}")
    for label, path in (("confirmation(fresh)", f"reports/fixv2_engine_act5s_{arm}_fresh.json"),
                        ("diagnostic(train-bank)", f"reports/fixv2_engine_act5s_{arm}_trainbank_DIAGNOSTIC.json")):
        try:
            e=json.load(open(path))
        except Exception:
            print(f"  {label}: UNEVALUATED (missing)"); continue
        print(f"  {label}: {e.get('gate_status','UNEVALUATED')}"
              + ("" if e.get("gate_status")=="EVALUATED" else f" reason={e.get('reason','')}"))
        if e.get("gate_status") == "EVALUATED":
            d=e["decision"]
            print(f"    LR {d['probes']['left_right']['accuracy']:.1%} "
                  f"JUMP {d['probes']['jump_noop']['accuracy']:.1%}")
PY
log "pipeline3 complete"
