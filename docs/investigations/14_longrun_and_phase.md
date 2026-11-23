# 14 — 10 h long run (`edm96_long`), 5 k validation, and what the generated-history phase is

## Run
- Started 2026-11-22 23:21 UTC, detached pid 1741138, out `data/ckpt/edm96_long`, log `/tmp/edm96_long.log`.
- Command: `-m gamewm.train.edm96_train --steps 110000 --gen-frac 0.25 --ckpt-every 5000 --val-every 5000 --media-every 500 --out data/ckpt/edm96_long` (from scratch, boundary 88000).
- Dataset: frozen native 96×64/16 Hz, pools `{5: 310150, 6: 249143, 7: 196724}`, valid 0.837, content sha256 in the checkpoint config.
- Watchdog (independent of any LLM): `/tmp/edm96_watchdog.sh`, pid 1750819, 5-min ticks, log
  `/tmp/edm96_long_watch.log`; resumes from `last.pt` on death, warns at ≥83 °C or <8 G, stop with
  `touch /tmp/edm96_watch.stop`.

## Health at step ~7.3 k (00:03 UTC)
| metric | value |
|---|---|
| loss | 1.52 → **0.0405** (ema 1.161) |
| step rate | ~0.34 s/step (watchdog deltas 850/875 steps per 300 s) |
| GPU | 67–71 °C, 1171 MiB |
| disk | 40 G free; 195 MB of artifacts, `last.pt` 87.6 MB |
| checkpoints | `ckpt_0005000.pt` + `last.pt` |

**Validation at step 5000: val_loss 0.078206, val_PSNR 27.636 dB, h1 32.543 / h2 28.636 /
h3 25.507 / h4 23.859** — **byte-identical to the 20 k preliminary's step-5000 row**, which is the
expected consequence of identical recipe+seed+data and a useful determinism check across runs.

## The 3 s "dark patches" question (answered with evidence)
At equal step counts the two runs are identical: `edm96_long`'s step-2500 grid and the preliminary's
step-2500 grid have the **same md5** (`cae0bc0a…`). The dark/mushy model column is the
under-trained + EMA-lag regime (EMA 0.999 is still dominated by init at 0.5–3 k steps); it clears
by ~7–10 k (the preliminary's 10.5 k grid is clean). Not a regression in the long run.

## What the generated-history phase is (and is not)
- The 0.8 phase switch and the 25%-of-post-boundary generated branch are **this repo's plan v8
  addition**, not something DIAMOND published.
- The vendored `third_party/diamond` contains only `blocks.py`, `data.py`, `utils.py`, `diffusion/`
  — **no training script** — so the checkout cannot confirm DIAMOND's schedule either way.
- Per the paper, DIAMOND trains single-step with **real context frames** (teacher forcing) and
  rolls out autoregressively at inference; long-horizon quality comes from the EDM formulation
  (continuous noise, preconditioning, σ-offset noise). There is no 80 % phase switch.
- Our ordinary phase already does light scheduled sampling: 25 % of ordinary updates use a 6-frame
  window whose second target's context contains the model's own detached, uint8-quantised sample.
  The post-boundary branch extends that to k ∈ {1,2} generated frames with a rebuilt 4-frame
  history.
- Consequence: the phase's value is a **hypothesis with gates**, not a known-good recipe —
  late-3 s free MSE ≤ 0.088, late-5 s ≤ 0.80× the matched GT-context control, free/reset ≤ 1.5.
  The matched control arm (same budget, feedback/generated history disabled) is what makes the
  claim falsifiable; it runs after this long run.

## Prediction to check at 80 k (ordinary-only; the generated phase starts at 88 k)
- render h1 ~34–36 dB, h4 ~26–28 dB; 1 s rollouts convincing; 3 s plausible-but-drifting
  (late-3 s free MSE ~0.10–0.18, free/reset ~1.5–2.5); 5 s clearly degraded.
- Falsifiers: h1 < 30 dB at 20 k (recipe problem), dark patches persisting past ~12 k, or no
  free/reset improvement after the generated phase.
