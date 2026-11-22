# gamewm investigations — start here

This folder is the **scientific chain of thought** of the gamewm project: what was tried, why,
what the evidence was, what was accepted/rejected, and what is still open. A new model or human
should be able to resume from the repository alone.

## What this project is

A pixel-space, **action-conditioned world model** for **SuperTux level 1 (`welcome_antarctica`)**:
48×36 RGB at 20 fps, 6-bit discrete action masks (LEFT=1, RIGHT=2, JUMP=4, ACTION=8, DOWN=16,
UP=32). It predicts the next 4-frame chunk (0.2 s) from 16 context frames + actions and slides the
window to roll out several seconds, with the goal of being playable in real time on an RTX 3060
laptop (6 GB).

Architecture (current): x0-flow matching DiT, patch `(4,6,6)` over 4 frames, dim 256, depth 8,
heads 4, `in_ch=9` (last frame 3ch + 6-bit mask channels), AdaLN-zero blocks, action MLP added to
the timestep embedding, one-step sampler for rollouts. ~10.31 M params.

## Hard requirements (user goal)

1. **Render properly** — coherent frames, no checkerboard/patch seams, no blurry mean-collapse;
   sharpness/edge/LPIPS close to GT on h1–h4 and in 3 s rollouts.
2. **Action-conditioned** — certified same-state engine-bank gates: LEFT/RIGHT ≥80% **and** each
   direction reaching ≥50% of its own engine displacement; JUMP/NOOP ≥80% with ≥50% of engine jump
   excursion; ≥50 distinct measurable held-out groups per probe; plus a demo that **visibly**
   walks left, walks right and jumps.
3. **Stable 3–5 s rollouts** — late 3 s free MSE ≤0.088; late 5 s free MSE ≤0.80× matched
   GT-context-trained control; free/reset drift ≤1.5× in late bands; degradation beyond 5 s
   acceptable.
4. **Mandatory long run** — at least one continuous 6–10 h run (multi-day if slope positive), but
   **only after jump and walking visibly work** (user instruction). It is a hard-gated launch,
   not optional.
5. Constraints: assume the Mac/M5 pilot does not exist (3060-only decisions); new runs only from
   this run's checkpoints (pinned 30k EMA / 60k final / later this-run checkpoints); no gate claim
   without the certified measurement; every code/config change reviewed before launch.

## Reading order

0. **`docs/goals/`** — binding goal (newest file is active; currently
   `2026-11-22_04_action-first-gating.md`).
1. `01_method.md` — measurement philosophy, gate definitions, review process, rules.
2. `02_timeline.md` — chronological phases, runs, commits, what each experiment concluded.
3. `03_data_and_banks.md` — dataset, engine bank construction, the bugs that made banks unusable.
4. `04_action_control.md` — the LEFT/RIGHT failure: hypotheses, probes, input bug, plan v3.
5. `05_long_horizon.md` — generated-context curriculum, depth-24, long5s pilot results, plateau.
6. `06_render_and_seams.md` — render metrics, evaluator bugs/fixes, postconv-vs-noconv seam A/B.
7. `07_failures_and_lessons.md` — every significant mistake, why it happened, how to avoid it.
8. `08_metrics_ledger.md` — all numbers with their evaluator/manifest version.
9. `09_decisions.md` — ADR-style decisions (D1, D2, …) and the reasoning.
10. `10_current_state_and_next.md` — what is running, what is blocked, exact next actions.
11. `11_goal_history.md` — how/why the goal changed over time (link to `docs/goals/`).

## Ground rules for a new model

- Do not trust any pre-2026-11-22T17:00 metric that is not re-measured with the current evaluators.
  Several historical claims are **withdrawn** (see 01_method and 07_failures).
- Do not warm-start from old chained checkpoints; only this lineage.
- The old cached engine bank (`data/engine_bank/l1_branch_bank.npz`) is legacy/unevaluable; the
  aligned `*_v10_distinct.npz` banks are the ones to use.
- The certified action gate is `src/gamewm/scripts/action_gate_v2.py` (once merged); the legacy
  `engine_bank score` CLI is diagnostic-only.
- Everything runs on the laptop (`ssh laptop`), detached jobs via `scripts/detach.sh`, dashboard on
  `:7860`; GPU-only for training/evals (`GAMEWM_ALLOW_CPU=1` only for tests).
