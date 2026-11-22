# Goal v2 — Mac/M5 pilot out of scope (2026-11-22)

**Status:** SUPERSEDED by `03_mandatory-long-run.md` / `04_action-first-gating.md`.
**Change vs v1:** added a hard scope constraint after the Mac/M5 capacity pilot was consuming
attention.

## What changed and why

The Mac/M5 pilot (MPS throughput/capacity check, auto-commit to R2, Mac result branches) is to be
**treated as nonexistent** for planning and decisions. Reason (user): decisions must be 3060-only;
Mac work was distracting from the actual acceptance goals.

## Full goal text at this version

1. RENDER PROPERLY (as v1).
2. ACTION-CONDITIONED (as v1).
3. STABLE 3–5 s ROLLOUTS (as v1).
4. **Hard constraint:** assume the Mac/M5 pilot does not exist. Do not plan around, wait on, or
   include it in any decision; all training, experiments and scaling decisions are RTX-3060-only
   (or a rented CUDA GPU if ever needed).
5. Never warm-start from old chained checkpoints; new runs only from this run's checkpoints; all
   runs train/evaluate the 3–5 s rollouts objective.
6. Process: review every code/config change; detached jobs; dashboard; no unmeasured gate claims;
   withdrawn claims stay withdrawn until re-measured.
