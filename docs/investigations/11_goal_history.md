# 11 — Goal history (why the objective changed)

The binding goal lives in `docs/goals/`; **the highest-numbered file is active**. This page records
goal changes and their consequences for experiments. When reading an old investigation or report,
check which goal version was active then — acceptance criteria changed over time.

## Versions

| version | file | date | change | consequence for work |
|---|---|---|---|---|
| v1 | `2026-11-22_01_initial.md` | 2026-11-22 | initial three acceptance goals (render, action gates, 3–5 s stability) + 3060 process constraints | established gates and the "no unmeasured claim" rule; early runs measured against rough gates |
| v2 | `2026-11-22_02_mac-out-of-scope.md` | 2026-11-22 | Mac/M5 pilot treated as nonexistent; 3060-only decisions | stopped planning around Mac capacity/throughput; investigations after this point ignore Mac results |
| v3 | `2026-11-22_03_mandatory-long-run.md` | 2026-11-22 | added mandatory ≥6–10 h run deliverable (multi-day if slope positive) | long-run planning became mandatory; short pilots only for recipe validation |
| v4 (ACTIVE) | `2026-11-22_04_action-first-gating.md` | 2026-11-22 | mandatory long run hard-gated on **visible jump + walking** and certified action gate; defined certified gate + deployed-sampler/demo requirements | current work: fix LEFT/RIGHT measurement (bank/tracker/loader) and train action-conditioned motion before any long run |

| v5 (ACTIVE) | `2026-11-22_05_edm-architecture.md` | 2026-11-22 | sharp turn to DIAMOND-style 96×64/16 Hz/12-ID EDM U-Net on the existing dataset; sol+user approval gates; pilot claims withdrawn until corrected | current work: adapt dataset/code, sol review, user approval, then pilot/long run |

## What changed in practice

- **v1 → v2:** Mac runs (throughput pilot, auto-commit, R2 uploads) are ignored in decisions. Any
  Mac numbers in old messages/reports are out of scope.
- **v2 → v3:** the project must produce at least one 6–10 h continuous run. This is why long-run
  planning, checkpoint rotation, thermal config (firmware fans / 90 W / gaming profile), resume
  safety and periodic gates matter.
- **v3 → v4 (current):** "action works" is not "JUMP works". The user tested the live demo: jump
  felt automatic and arrows dead. Root causes investigated: sampler-step behavior (JUMP disappears
  at 4 steps), play.py toggle input bug, and the model genuinely producing ~0 horizontal motion
  (see `04_action_control.md`). The long run cannot start until jump and walking are visible and the
  certified gate passes; no fallback.

## How to use this

1. Read `docs/goals/` newest file first (currently `2026-11-22_05_edm-architecture.md`).
2. For any old report/claim, check the timestamp against the versions above and prefer the
   measurement rules in `01_method.md`.
3. If requirements change again, add a new file to `docs/goals/` (never edit past goals) and add a
   row here explaining the consequence.
