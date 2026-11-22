# LEFT/RIGHT action-control fix plan

## Root cause (hypothesis)

The 60k model was trained with:
- the old engine bank: 58 states but only ~19 visually distinct, near-static/duplicate branches,
  all four branches sliced at the LEFT onset (misaligned RIGHT/JUMP/NOOP clips);
- chunk-level action conditioning: one 6-bit mask per 4-frame chunk, attached to the input
  frame, with a small action MLP added to the timestep embedding;
- a small action-data fraction (2 bank slots/batch) relative to real data.

So the model can predict "continue the scene" without using the action (JUMP survives because it
is the only strongly visible outcome), and LEFT/RIGHT reads as no-op. This is a training-signal
problem first, an architecture problem second.

## Plan (ordered; each change sol-reviewed before launch)

### Phase 0 — honest measurement (hours, no retraining)
- Finish bank round-6 -> merge `fix/bank-scorer` (standalone `action_gate_v2`, same-observable
  player tracker, real positive control on the held-out cohort, >=50 distinct measurable groups,
  group bootstrap, overlap exclusion).
- Rebuild + audit the v10 banks with the fixed builder (per-branch own onsets, full-window
  validation, group-aware train/holdout, frozen manifest optional).
- Run `action_gate_v2` on the EXISTING 60k checkpoint: this is the honest LEFT/RIGHT/JUMP
  baseline; no model changes needed.
- Success: real positive control PASSES; per-probe accuracy + CI + displacement magnitudes
  reported; no action claim without it.

### Phase 1 — more/better action data (hours)
- Expand the bank: raise states (e.g. 58->120 train, 60->80 fresh), denser prefix sampling
  (prefix-step 10->6-8) to increase visually distinct states; keep 60-frame branches.
- Add branch patterns beyond constant masks: LEFT, RIGHT, JUMP, NOOP, plus reversal
  (hold RIGHT then LEFT), left-jump, right-jump, and stop-go; verify each branch's own onset
  and mask at the aligned capture tick.
- Group-aware split; exclude train groups from fresh confirmation; report distinctness counts.
- ActionBankDataset: keep 4-branch co-sampling; raise action bank slots per batch (n_bank 2->4)
  and ensure each batch contains matched states across actions (contrastive signal).
- Pilot: action+5 s arm 15k from the pinned 30k EMA; measure with `action_gate_v2`.
- Success: certified LEFT/RIGHT accuracy materially above the 60k baseline; displacement
  magnitude >= 50% of engine on both probes.

### Phase 2 — stronger action conditioning (code, ~1 day)
- Per-frame action conditioning: replace the single chunk mask with per-frame action signals
  (e.g. per-frame action embedding added to frame tokens, or per-frame mask channels) so a turn
  can start mid-chunk instead of only at chunk boundaries.
- Auxiliary action-prediction head from the model's hidden features (predict the 6-bit mask of
  each generated frame), small weight, to force decoding of action information.
- Keep action dropout low (0.05-0.10) and re-tune the action MLP width if needed.
- Pilot: 15k action+5 s from the pinned 30k EMA; measure with `action_gate_v2` + render/stability.
- Success: LEFT/RIGHT >=80% on the certified fresh bank (>=50 distinct measurable groups) and
  JUMP/NOOP >=80%; no render/stability regression.

### Phase 3 — mandatory long run (6-10 h)
- Launch the combined best recipe (Phase 1/2 winners + long-horizon objective strengthened:
  higher generated-context probability/weight, full-depth draws, optionally longer windows
  for a 7-8 s reach) for 6-10 h from this run's checkpoints only.
- Periodic gates + pinned checkpoints; evaluate all three goals at the end.
- If the slope is positive at 6-10 h, extend toward multi-day (WSD).

### Fallbacks if certified LEFT/RIGHT stays low
1. Capture more real leftward/reversal/left-jump footage (data diversity is the dominant lever).
2. Increase action bank fraction further / train action-only phases.
3. Strengthen conditioning: per-frame actions + action-prediction aux loss (Phase 2), larger
   action MLP, or explicit action token per frame.
4. Capacity (dim 384 / depth 12) only if a small ablation shows it helps; otherwise avoid.

## Measurement rules
- No accuracy claim without `action_gate_v2` gate_status=EVALUATED, real positive control PASS,
  >=50 distinct measurable held-out groups per probe, group bootstrap CIs, and displacement
  magnitudes vs the engine.
- Keep the old withdrawn numbers withdrawn; report the 60k baseline first, then each phase's
  delta with the same bank/manifest.
- Demo evidence (paired LEFT/RIGHT and JUMP/NOOP clips) is re-run after each phase.
