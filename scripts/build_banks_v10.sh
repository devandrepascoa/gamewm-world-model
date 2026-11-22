#!/bin/bash
set -euo pipefail
G=/home/andrepascoa/Documents/deepseek-harness/default-workspace/gamewm
cd "$G"
LOCK="${GAMEWM_BANK_LOCK:-/tmp/gamewm_bankbuild.lock}"
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "another bank build holds the lock; waiting..."
  flock 9
fi
mkdir -p reports
have_bank() {
  python3 - "$1" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
fp = Path(sys.argv[1] + ".frozen.json")
if not p.exists() or not fp.exists():
    sys.exit(1)
try:
    man = json.loads(fp.read_text())
    ok = man.get("positive_control", {}).get("status") == "OK" and int(man.get("n_groups", 0)) >= 50
except Exception:
    ok = False
sys.exit(0 if ok else 1)
PY
}
if have_bank data/engine_bank/l1_branch_bank_v10_distinct.npz && have_bank data/engine_bank/l1_branch_bank_fresh_v10_distinct.npz; then
  echo "banks already built+audited+certified; skipping"
  exit 0
fi
build_and_audit() {
  local states="$1"; local start="$2"; local raw="$3"; local distinct="$4"; local tag="$5"
  echo "building $tag bank ($states states, prefix-start $start)"
  .venv/bin/python -m gamewm.scripts.engine_bank build --states "$states" --workers 16 \
    --prefix-step 10 --prefix-start "$start" --out "$raw"
  echo "auditing $tag bank"
  local rc=0
  local ref="data/engine_bank/l1_branch_bank.npz"
  if [ "$tag" = "fresh" ]; then
    ref="data/engine_bank/l1_branch_bank_v10_distinct.npz"
  fi
  .venv/bin/python -m gamewm.scripts.bank_audit --bank "$raw" \
    --ref "$ref" --write-distinct "$distinct" || rc=$?
  if [ "$rc" = "2" ]; then
    echo "AUDIT_INSUFFICIENT $tag bank (<50 distinct)" | tee "reports/bank_${tag}_INSUFFICIENT.txt"
  elif [ "$rc" != "0" ]; then
    echo "bank audit CRASHED for $tag (rc=$rc)" >&2
    exit 1
  fi
  # bank_audit writes the distinct frozen manifest; make sure it exists
  if [ ! -f "$distinct.frozen.json" ]; then
    echo "missing distinct frozen manifest: $distinct.frozen.json" >&2
    exit 1
  fi
  .venv/bin/python - "$distinct" <<'PY'
import json, sys
man = json.loads(open(sys.argv[1] + ".frozen.json").read())
aud = man.get("audit", {})
pc = man.get("positive_control", {})
print(f"  {sys.argv[1]}: states {man.get('states')}, groups {man.get('n_groups')}, "
      f"overlap_with_ref {aud.get('overlap_with_ref')}, pc {pc.get('status')}, "
      f"source_sha_verified {man.get('source_sha_verified')}")
PY
}
build_and_audit 58 0 data/engine_bank/l1_branch_bank_v10.npz \
  data/engine_bank/l1_branch_bank_v10_distinct.npz train
build_and_audit 60 60 data/engine_bank/l1_branch_bank_fresh_v10.npz \
  data/engine_bank/l1_branch_bank_fresh_v10_distinct.npz fresh
echo BANK_BUILD_DONE
