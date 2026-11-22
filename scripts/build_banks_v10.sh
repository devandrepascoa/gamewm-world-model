#!/bin/bash
set -euo pipefail
G=/home/andrepascoa/Documents/deepseek-harness/default-workspace/gamewm
cd "$G"
exec 9>/tmp/gamewm_bankbuild.lock
if ! flock -n 9; then
  echo "another bank build holds the lock; waiting..."
  flock 9
fi
have_bank() {
  python3 - "$1" <<'PY'
import sys, numpy as np
try:
    z = np.load(sys.argv[1], allow_pickle=True)
    ok = ("ctx" in z.files) and (int(z["audit_eligible"][0]) if "audit_eligible" in z.files else 0) > 0
except Exception:
    ok = False
sys.exit(0 if ok else 1)
PY
}
if have_bank data/engine_bank/l1_branch_bank_v10_distinct.npz && have_bank data/engine_bank/l1_branch_bank_fresh_v10_distinct.npz; then
  echo "banks already built+audited; skipping"
  exit 0
fi
cd /home/andrepascoa/Documents/deepseek-harness/default-workspace/gamewm
.venv/bin/python -m gamewm.scripts.engine_bank build --states 58 --workers 16 --prefix-step 10 --out data/engine_bank/l1_branch_bank_v10.npz
.venv/bin/python -m gamewm.scripts.bank_audit --bank data/engine_bank/l1_branch_bank_v10.npz --ref data/engine_bank/l1_branch_bank.npz --write-distinct data/engine_bank/l1_branch_bank_v10_distinct.npz || true
.venv/bin/python -m gamewm.scripts.engine_bank build --states 60 --workers 16 --prefix-step 10 --prefix-start 60 --out data/engine_bank/l1_branch_bank_fresh_v10.npz
.venv/bin/python -m gamewm.scripts.bank_audit --bank data/engine_bank/l1_branch_bank_fresh_v10.npz --ref data/engine_bank/l1_branch_bank_v10.npz --write-distinct data/engine_bank/l1_branch_bank_fresh_v10_distinct.npz || true
echo BANK_BUILD_DONE
