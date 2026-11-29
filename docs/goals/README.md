# Goals — versioned, active goal lives in the newest file

This folder records the **binding objectives and constraints** for the project. When goals change,
add a NEW file; do not rewrite history.

## Convention

- File name: `YYYY-MM-DD_NN_short-slug.md` (NN increments per day).
- **The active goal is the highest-numbered file in this folder** (latest by name). Everything else
  is superseded but kept for the record.
- Every new goal file must state: date/time, status (ACTIVE / SUPERSEDED by …), what changed vs the
  previous goal and why, and the full goal text (requirements + hard constraints + measurement
  rules) so it is self-contained.
- Investigations must reference goal changes: `docs/investigations/11_goal_history.md` indexes
  them, and time-stamped experiment notes should say which goal version they were run under.
- The goal text is not optional flavour: requirements (render/action/stability), mandatory runs,
  scope exclusions (Mac), checkpoint lineage rules and measurement rules are binding acceptance
  criteria.

## Index

| file | status | summary |
|---|---|---|
| `2026-11-22_01_initial.md` | superseded | three acceptance goals (render, action gates, 3–5 s stability), 3060 training constraints |
| `2026-11-22_02_mac-out-of-scope.md` | superseded | hard constraint: assume the Mac/M5 pilot does not exist; 3060-only decisions |
| `2026-11-22_03_mandatory-long-run.md` | superseded | mandatory ≥6–10 h training run is a required deliverable (multi-day if slope positive) |
| `2026-11-22_04_action-first-gating.md` | superseded | jump + walking must visibly work before the mandatory long run / scaling; certified action gate is a hard launch gate for the long run |
| `2026-11-22_05_edm-architecture.md` | superseded | pixel EDM candidate |
| `2026-11-29_06_df-transformer.md` | superseded | pixel diffusion-forcing transformer |
| `2026-11-29_07_latent-world.md` | superseded | scratch latent world model and nine-hour first experiment |
| `2026-11-29_08_residual-world.md` | superseded | scratch residual world model and 48–72 h quality campaign |
| `2026-11-29_09_vae-latent-world.md` | superseded | learned VAE and 96-token absolute-latent dynamics |
| `2026-11-29_10_vae-codec-admission.md` | superseded | 30 dB on the existing mirrored codec export protocol |
| `2026-11-29_11_codec-relative-evaluation.md` | superseded | codec ceiling, dynamics PSNR and headroom |
| `2026-11-29_12_passive-gpu-monitoring.md` | superseded | passive GPU telemetry with training governed by deadline and step count |
| `2026-11-29_13_two-target-feedback.md` | superseded | two supervised targets with detached RGB8 feedback and pixel-noise conditioning |
| `2026-11-29_14_playable-vae-demo.md` | superseded | interactive latent demo and separately measured fast playback defaults |
| `2026-11-29_15_deployment-rollout-eval.md` | **ACTIVE** | primary one-shot rollout scores, separate historical Heun series |

Active goal: `2026-11-29_15_deployment-rollout-eval.md`.
