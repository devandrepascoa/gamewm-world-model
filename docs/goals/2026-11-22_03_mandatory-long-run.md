# Goal v3 — mandatory 6–10 h training run (2026-11-22)

**Status:** SUPERSEDED by `04_action-first-gating.md`.
**Change vs v2:** a continuous 6–10 h run became a **required deliverable**, not an option.

## What changed and why

User: "make this days long training runs, or at least 6 hour long, 10 hour long… I want it."
The project must include at least one continuous 6–10 h training run (extend to multi-day/WSD if
the slope is positive). Short 15–30 min pilots are only for recipe validation; the real training
targets get full-length runs.

## Full goal text at this version

1. RENDER PROPERLY (as v1).
2. ACTION-CONDITIONED (as v1, certified gates).
3. STABLE 3–5 s ROLLOUTS (as v1).
4. **MANDATORY LONG RUN (not optional, not conditional):** at least one training stage MUST be a
   continuous 6–10 hour run (extend to multi-day/WSD if the slope is positive). Schedule it after
   the correctness gate and recipe-validation pilots, using this run's checkpoints only, with the
   3–5 s objective, periodic gates (~2.5–5k steps), pinned/kept checkpoints, resume safety, and
   dashboard monitoring.
5. Hard constraint: assume the Mac/M5 pilot does not exist (3060-only decisions).
6. Never warm-start from old chained checkpoints; new runs from this run's checkpoints only.
7. Process: review every code/config change; detached jobs; dashboard; no unmeasured gate claims.
