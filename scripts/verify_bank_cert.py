#!/usr/bin/env python3
"""Verify a bank's frozen manifest: SHA + positive-control verdict.

Always writes reports/action_gate_UNEVALUATED.txt on any failure, then exits
3 for UNEVALUATED (no crash) and 1 for an unrecoverable error.  Exit 0 = certified.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fail(reason, code=3):
    out = ROOT / "reports" / "action_gate_UNEVALUATED.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("ACTION GATE UNEVALUATED: " + str(reason) + "\n")
    print("UNEVALUATED: " + str(reason), file=sys.stderr)
    sys.exit(code)


def check(path):
    p = Path(path)
    if not p.exists():
        fail(f"bank missing: {path}")
    fp = Path(path + ".frozen.json")
    if not fp.exists():
        fail(f"missing frozen manifest: {fp}")
    try:
        man = json.loads(fp.read_text())
    except Exception as exc:
        fail(f"malformed frozen manifest {fp}: {exc}")
    if man.get("sha256") != sha256(p):
        fail(f"manifest SHA mismatch for {path}")
    pc = man.get("positive_control", {}).get("status")
    if pc != "OK":
        fail(f"positive control is {pc} for {path}: {man.get('positive_control', {}).get('reason','')}")
    if int(man.get("n_groups", 0)) < 50:
        fail(f"only {man.get('n_groups')} distinct groups for {path} (<50)")
    return man


if __name__ == "__main__":
    if len(sys.argv) < 2:
        fail("usage: verify_bank_cert.py BANK [BANK ...]")
    try:
        for p in sys.argv[1:]:
            man = check(p)
            print(f"certified: {p} sha {man['sha256'][:16]}... pc OK groups {man['n_groups']}")
    except SystemExit:
        raise
    except Exception as exc:
        fail(f"verification crashed: {exc}", code=1)
