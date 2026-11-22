# 09 — Decision record (ADR-style)

D1. **Pixel-space x0-flow DiT, 1-step sampler** (not diffusion UNet/EDM). Reason: real-time
    (~18 ms/chunk) on a 6 GB 3060; direct clean-frame prediction; chunked rollout. DIAMOND's UNet/
    upsampler/RL heads are tuned to big-compute, display-resolution, RL-agent settings.
D2. **Chunked 16-context/4-target windows, 48×36 @20 fps, 6-bit masks.** Matches the game and the
    latency budget; playable action updates every 0.2 s.
D3. **116-frame windows + generated-context curriculum to depth 24** for the 3–5 s objective.
    Generated history is detached; loss on the endpoint chunk. Reason: long-horizon training
    without full backprop cost.
D4. **Post-conv seam fix rejected** after a matched 15k A/B showed no material difference. Simpler
    architecture kept.
D5. **Legacy action gate invalid → all action numbers withdrawn.** New design: same-observable
    camera-compensated player tracker; real positive control; shuffled/inverted negatives;
    ≥50 distinct measurable groups; per-direction displacement floors; frozen manifests;
    counterfactual mask swaps.
D6. **Bank production rebuilt**: scripted NOOP fork pause; per-branch own onsets; full-window mask/
    telemetry validation; group-aware splits; audit to a distinct bank. Reason: old bank
    misaligned/duplicated/unaudited.
D7. **Matched-pair action loader** (same fork state/offset/draws; LEFT/RIGHT pairs; JUMP/NOOP
    allocation; group-aware; fail closed). Reason: paired contrastive signal under a single MSE
    loss, no new architecture required.
D8. **Certification and pilot training decoupled**: pilot training needs the rebuilt bank + loader;
    only the mandatory long run is gated on certified action + visible demo.
D9. **Action base = `l1_long5s60k/final.pt`** (better short-horizon render than 60k, same lineage,
    116f/depth-24 recipe already in the weights). Action configs `l1_act5s_{gen,ctl}_v2`.
D10. **Sampler steps matter**: certify/demo at deployed steps; 4+ steps loses JUMP in current
     checkpoints. Prefer 1 step for action fidelity until a multi-step-aware recipe exists.
D11. **Do not tune the long-horizon objective before action works** (user instruction). The 6–10 h
     run will tune it inside the run; the launch is gated on jump+walking visibly working.
D12. **CSV durability: minimal append-only design.** No rewrite/trim/rotation/schema migration;
     dashboard skips unparseable rows. Reason: heuristics caused data loss; crash-edge perfection
     is not goal-critical.
D13. **Checkpoint/eval policy**: EMA at fixed steps; deterministic frozen eval noise; test split
     final-only by default; explicit ckpt rotation; step-verified checkpoint names.
D14. **Review routing**: sol-medium for reviews (current user instruction); astra-medium was used
     for the adversarial review and some fix rounds. Resets via `codex-reset`.
D15. **3060-only**: ignore Mac/M5 pilot in plans/decisions (user instruction). All runs/evaluations
     here are CUDA on the laptop.
D16. **Demo input**: latch/hold semantics, jump momentary, no toggling. Reason: OpenCV has no
     key-up; toggling made controls feel automatic/dead.
D17. **Run only from this lineage's checkpoints**; no old chained warm starts.
D18. **No gate claim without frozen evidence** (bank/ckpt sha, sampler steps, seed, cohort, PC
     verdict); stale manifests must be replaced on every exit path.
D19. **Runs are detached and resumable** (`scripts/detach.sh`, `last.pt` resume; auto-resume
     watchdog for multi-hour runs); dashboard and thermal config (firmware fans, 90 W, gaming
     profile) are part of long-run readiness.
D20. **Document investigations here** (docs/investigations/) as experiments/decisions happen;
     keep this folder current (AGENTS.md rule).

D21. **Sharp turn to a pixel EDM U-Net (DIAMOND-style) after the DiT action failure.** The
     user-directed pilot at native 48×36 with 4-frame history and 6-bit action IDs beat the DiT on
     one-step PSNR (31.0 vs ~27), 5 s rollout PSNR (19.1 vs 16.5), action differential (LEFT/RIGHT
     both sign-correct, LR contrast −16.4 px vs −4.0) and latency (p95 16 ms at 2 steps). Decision:
     continue the EDM architecture (longer run + generated-history phase) and make it the candidate
     for the mandatory 6–10 h run; the DiT lineage remains the fallback and comparison baseline.
     Details: `docs/investigations/12_sharp_turn_edm.md`.
