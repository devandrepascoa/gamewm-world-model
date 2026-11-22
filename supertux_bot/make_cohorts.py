#!/usr/bin/env python3
"""Freeze the evaluation cohorts: a small preview cohort reserved for dashboard media (so
qualitative videos never consume the quantitative test cohort) and the remaining test runs as the
eval cohort. Deterministic (sorted test names), written next to the dataset manifest.

usage: GAMEWM_ROOT=<repo> python supertux_bot/make_cohorts.py [--preview-n 4]
"""
import argparse
import json
import os
from pathlib import Path

G = Path(os.environ.get("GAMEWM_ROOT", Path(__file__).resolve().parents[1]))
DATA = G / "data" / "supertux_l1_96_16"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview-n", type=int, default=4)
    args = ap.parse_args()
    man = json.loads((DATA / "manifest.json").read_text())
    test = sorted(e["name"] for e in man["levels"] if e["split"] == "test")
    if len(test) <= args.preview_n:
        raise SystemExit("not enough test runs for a distinct preview cohort")
    preview = test[: args.preview_n]
    eval_ = [n for n in test if n not in set(preview)]
    doc = {
        "source": "supertux_bot/make_cohorts.py (deterministic: sorted test run names)",
        "note": "preview = dashboard media only; eval = all reported metrics",
        "preview": preview,
        "eval": eval_,
    }
    (DATA / "cohorts.json").write_text(json.dumps(doc, indent=1))
    print("preview", preview)
    print("eval runs", len(eval_))


if __name__ == "__main__":
    main()
