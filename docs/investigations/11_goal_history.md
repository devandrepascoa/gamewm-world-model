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

1. Read `docs/goals/` newest file first (currently `2026-11-29_12_passive-gpu-monitoring.md`).
2. For any old report/claim, check the timestamp against the versions above and prefer the
   measurement rules in `01_method.md`.
3. If requirements change again, add a new file to `docs/goals/` (never edit past goals) and add a
   row here explaining the consequence.

## 2026-11-29 — v6 to v7

[Goal v7](../goals/2026-11-29_07_latent-world.md) changes the candidate from pixel-space diffusion forcing to a scratch tokenizer and latent transformer, with a single nine-hour first experiment. It keeps the previous U-Net as the quality reference and carries forward the matched playable-release gates.

## 2026-11-29 — v7 to v8

The laptop's v7 telemetry showed 200 MiB peak allocator reservation on a 6 GB device. The user replaced the nine-hour cap with a 48–72 h quality campaign and requested a scratch design. The candidate in [goal v8](../goals/2026-11-29_08_residual-world.md) uses an invertible residual transform, finer patches, greater denoiser capacity and generated-history training. The U-Net defines the matched quality floor.

## 2026-11-29 — v8 to v9

[Goal v9](../goals/2026-11-29_09_vae-latent-world.md) makes the funded learned-codec trial the active candidate. It uses 6× scalar compression and moves the 384-token model to a 96-token denoiser of absolute next latents. V8's training mix, Heun sampler, thermal guard and release gates carry forward.

## 2026-11-29 — v9 to v10

[Goal v10](../goals/2026-11-29_10_vae-codec-admission.md) sets the codec production gate to 30.0 dB pooled and at frame five on the existing mirrored test-window export. The funder accepted the step-128,000 codec after inspecting worst-case reconstructions. All downstream quality gates carry forward.

## 2026-11-29 — v10 to v11

[Goal v11](../goals/2026-11-29_11_codec-relative-evaluation.md) moves the VAE matched denoise and short rollout release gates into codec-relative RGB8 space. It preserves raw PSNR, codec admission, checkpoint lineage, action gates and the long stability criteria.

## 2026-11-29 — v11 to v12

[Goal v12](../goals/2026-11-29_12_passive-gpu-monitoring.md) removes the sampled temperature abort, cooldown waits and duty pacing. NVML observes temperature and memory. Hardware protection stays with the NVIDIA driver and firmware. The evaluation recipe, checkpoints, wall deadline and update budget carry forward.

## 2026-11-29 — v12 to v13

[Goal v13](../goals/2026-11-29_13_two-target-feedback.md) replaces the scheduled generated-history branch with always-on two-target feedback based on the `edm96_world` and `edm96_bal` branch logs. V13 keeps the seven-call sampler for evaluation and deployment and preserves the existing deadline, update budget and release gates.

## 2026-11-29 — v13 to v14

[Goal v14](../goals/2026-11-29_14_playable-vae-demo.md) adds an interactive demo on the shared evaluator RGB8 path. Ship one evaluation with a separate seven-call canonical setting. No campaign change or restart.

## 2026-11-29 — v14 to v15

[Goal v15](../goals/2026-11-29_15_deployment-rollout-eval.md) uses measured one-shot playback for primary rollout metrics, media and the unchanged numeric rollout gates. It preserves the Heun series for comparisons. Training continues with the existing v13 two-target loss and budget.
