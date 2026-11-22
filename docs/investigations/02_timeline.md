# 02 — Chronological timeline (what happened, in order)

Dates are 2026-11-22 unless noted. Commits are on branch `master` unless stated.

## Goal changes (binding)

- v1 initial three-requirement goal; v2 Mac out of scope; v3 mandatory 6–10 h run; **v4 (active)
  action-first gating** — see `docs/goals/` and `11_goal_history.md`. Experiments below are tagged
  by the goal version in force at the time.

## Phase A — dataset + first training

- SuperTux engine vendored (`vendor/supertux`), bot + session capture (`supertux_bot`), 48×36
  @20 fps dataset shards with per-split holdout masks.
- First models: 48×36 DiT variants; window experiments (64-frame windows, depth-11
  generated-context curriculum). Runs kept in `configs/l1_*`.
- Clean run `l1_clean60k` (from scratch, 60k steps, batch 8, lr 2e-4 cosine, mirror 0.5, edge
  loss 0.10, action dropout 0.10, t1_frac 0.25, 64-frame windows, depth-11 aux). Interrupted twice
  by host kills; resumed ~28–29k and ~58k from `last.pt`. **Pinned 30k EMA**
  (`data/ckpt/l1_clean60k_keep30k/`) and final 60k (`data/ckpt/l1_clean60k/final.pt`) are the
  lineage roots.
- Render result (fixed-clip 1-step protocol): **PSNR 27.23 / SSIM 0.922 / LPIPS 0.027**,
  moving-edge 0.0747. Routine val 24.8 / test 23.6 (8-step sampler).
- Action result at the time: JUMP 98.1%, LEFT/RIGHT 0%. Drift 15-chunk: free 0.0953 / reset
  0.0136 (ratio 7.02). **All of these were later re-interpreted/withdrawn** (see Phase C).

## Phase B — long-horizon recipe and seam pilot

- Introduced 116-frame windows (`window_extra: 96`, target ends 5 s after seed) with a
  generated-context curriculum to depth 24 (`p_max 0.25`, weight 0.5, ramp 2000) plus context
  noise/stale and edge loss — the "3–5 s objective".
- Seam hypothesis: patch seams cause checkerboard; added an optional zero-init 3×3 residual
  post-conv after unpatchify (`post_conv`). Two matched arms trained 15k from the pinned 30k EMA:
  `l1_seam_postconv` and `l1_seam_noconv`.
- Post-conv vs noconv result (corrected evaluator, 12-clip representative manifest):
  postconv 25.90 PSNR / 0.0467 LPIPS / edge-L1 0.0288 / 3 s free 0.0897 / 5 s free 0.0640
  (ratio 3.55); noconv 25.85 / 0.0477 / 0.0290 / 0.0898 / 0.0625 (ratio 3.46).
  **Conclusion: no material seam benefit → post-conv dropped** (simpler architecture wins).

## Phase C — adversarial review and the correctness crisis

- Fresh adversarial review (gpt-6.2-astra medium) found: invalid action gate (real footage failed
  it), bank_audit crash/misreporting, b16 output-collision hazard, 7-digit checkpoint filename
  mismatch, ckpt rotation disk leak, onset misalignment (all four branches sliced at LEFT onset),
  train/score overlap, resume RNG recreation, `evaluate.py` repeat baseline broadcasting bug,
  `quality_eval` PSNR cap + biased cohort, misleading drift ratio.
- Containment: pinned 60k baseline + sha256, killed action/long watchers, disabled b16 pipeline,
  fixed checkpoint names, trimmed old checkpoints.
- Two fix branches: `fix/trainer-eval` (correctness/eval) and `fix/bank-scorer`
  (measurement/bank). Reviewed round by round (astra medium then sol medium after the user
  switched model routing). Both took many rounds; see 07_failures for the sequence.

## Phase D — long-horizon pilot from 60k

- `l1_long5s60k`: 15k continuation from `l1_clean60k/final.pt`, 116-frame/depth-24,
  2 bank slots (action mix), 15k steps, lr 5e-5 cosine.
- Final: val 24.51, test 23.68; h1–h4 27.23/25.38/23.95/22.73; roll5 h4 24.62, h8 21.28,
  h12 19.57, h16 17.99, **h20 16.53** vs 60k baseline 16.56 → short horizons improved, **5 s flat**.
- This checkpoint is the current best base (render + short horizon) and the staged action-pilot
  init (`configs/l1_act5s_gen_v2.yaml`, `ctl_v2`).

## Phase E — action-control investigation (current)

- Probe on 60k: first-chunk horizontal displacement ~0 (LEFT +0.35 px, RIGHT −2.46 px vs real
  +13.7 px), i.e. **no action effect at all**, not autoregressive collapse.
- Sampler-step discovery: at 1 step JUMP contrast +3.1 px; at 4 steps JUMP disappears (~0) and
  both directions drift right (action-agnostic). The live demo default (4–6 steps) was sampling in
  the worst mode for action fidelity.
- Demo input bug: `play.py` toggled action bits per key event (OpenCV has no key-up), so holds
  flipped bits and taps stuck — this made jump look "automatic". Fixed by latch/hold semantics
  (`fix/play-input` branch).
- Bank rebuild: old bank had ~19 visually distinct states and broken/misaligned LEFT footage; the
  fixed builder initially rejected every state because the prefix used RIGHT mask, colliding with
  the RIGHT branch. Fixed by anchoring per-branch onsets on the scripted NOOP fork pause
  (all four onsets verified at frame 20 on a real capture). Rebuild then produced states.
- Matched-pair action loader implemented (`sample_matched`: same fork state/offset/draws,
  LEFT/RIGHT pairs plus JUMP/NOOP allocation, group-aware, fail-closed).
- `action_gate_v2` standalone gate implemented through many review rounds (same-observable
  tracker, positive control, ≥50 measurable groups, per-direction 50% floors, manifests,
  counterfactual diagnostic).
- Remaining sol findings being fixed: stale manifest on early return, median-ratio CI bug,
  EVALUATED-vs-pass semantics for sub-floor directions, loader sidecar filename mismatch +
  pair-cycle reset, builder accepted skew (needs strict pre-fork context/state check).

## Phase F — pending (expected order)

1. Finish bank audit + certified 60k baseline + counterfactual on the aligned bank.
2. Launch the **visible-walking pilot** (gen vs ctl, 15k, from `l1_long5s60k/final.pt`, matched
   L/R pairs). First success = visible directional motion; then certified gates.
3. If masks still don't move pixels: output-space displacement loss / centered embedding gain /
   per-frame conditioning (in that order).
4. Once jump+walking visibly work → **mandatory 6–10 h run** with the best recipe; long-horizon
   objective tuned inside that run, not pre-constrained.
