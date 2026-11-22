# Adversarial review 2026-11-22 — findings, containment, remediation

A fresh adversarial review (gpt-6.2-astra medium) audited the 3060 training/eval system after the
60k run. This file records what was found, what was withdrawn, what was contained, and what must
land before further gate claims.

## Withdrawn claims (do not cite until re-measured)

- **JUMP/NOOP 98.1% and LEFT/RIGHT 0.0%** — the cached engine-bank scorer is invalid as an
  action gate: applied to the real engine footage it scores 7/52 JUMP and 0/50 LR. JUMP states
  were selected by player world-y excursion but graded by whole-image vertical shift; LR compared
  background scroll to player world displacement. **No action pass/fail is valid from this bank.**
- **Fresh-bank confirmation** — `bank_audit --write-distinct` had a scalar-`meta` crash and stale
  metadata counts; build/pipeline swallowed audit failures; pipeline3 counted eligibility before
  per-action filtering and scored banks marked unevaluated.
- **Render PSNR 27.23 / LPIPS 0.027** — valid metric fixes were pending at the time (PSNR cap,
  cohort bias, repeat-baseline bug); treat as short-horizon, 12-clip, enemies-heavy cohort until
  rescored with the corrected evaluator + representative manifest.
- **Drift ratio 3.88→7.02** — the widening is mostly the GT-reset denominator improving; free
  late MSE worsened by +0.00335 (CI [0.00198, 0.00505]). Report absolute free MSE and the paired
  delta, not the ratio alone.

## Findings and fixes

| Area | Status |
|---|---|
| Engine-bank scorer observables (cross-observable, camera sign, JUMP window) | fix/bank-scorer round 2 (in progress) |
| Bank build alignment (all four branches sliced at LEFT onset) | fix/bank-scorer round 2 |
| Audit export/metadata/failure propagation, distinct-bank frozen manifest | fix/bank-scorer round 2 |
| Group-aware train/holdout split (duplicate leakage) | fix/bank-scorer round 2 |
| Pipeline fail-safe paths under `set -euo pipefail`; 5 s key lookup; fixv2 paths | fix/bank-scorer round 2 |
| Checkpoint rotation disk leak | merged (fix/trainer-eval) |
| Resume guards + RNG isolation + action-bank RNG state | merged (fix/trainer-eval) |
| Final-eval/final-test triggering off-cadence | merged (fix/trainer-eval) |
| `evaluate.py` repeat-last broadcasting; deterministic paired noise | merged (fix/trainer-eval) |
| Quality eval PSNR cap, cohort separation, paired repeat deltas, manifest validation | merged + round-5 durability fixes |
| Idle-row RNG in workers (resume mismatch) | fixed (parent sampler) + strict index bounds |
| Periodic test row durability / atomic resume trim | round-5 (in progress) |
| `b16` output collision hazard | contained (pipeline disabled, config out fixed) |
| 7-digit checkpoint filename vs evaluator paths | contained (pipelines fixed) |
| 60k baseline | pinned `data/ckpt/l1_clean60k_keep60k/` + sha256 |

## Containment done

- 60k baseline pinned with sha256 and config copy.
- Action/long-horizon watchers stopped; no action training until the bank/scorer is fixed and
  certified.
- b16 pipeline disabled (`pipeline2_b16.sh.DISABLED`) and config output path fixed.
- Old checkpoints trimmed; rotation leak fixed in code.
- Shared worktree kept on master; fixers work in isolated git worktrees.

## Gates (restated, no pass claim)

1. Render: fixed-evaluator h1–h4 PSNR/LPIPS/moving-edge on a representative frozen manifest.
2. Action: same-observable player-motion tracker, real positive control vs telemetry, shuffled/
   inverted negative controls, >=50 DISTINCT eligible held-out state groups per probe, group
   bootstrap, UNEVALUATED when unreliable.
3. Stability: absolute free-run MSE plus free/reset ratio at 3 s and 5 s (incl. late-5 s band
   h80–h100); degradation beyond 5 s acceptable.
