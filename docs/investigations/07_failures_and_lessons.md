# 07 — Failures, mistakes, and lessons (read this before trusting anything)

Each entry: what happened → why → rule to avoid repeating.

## Measurement failures

1. **Invalid action gate** (cross-observable, real footage failed its own gate). Rule: a gate must
   pass on real engine footage before it can grade a model; same observable real vs model.
2. **NaN bypass**: a valid track without a descending apex left `peak_up=NaN`; as the NOOP operand
   it bypassed comparisons (NaN comparisons are False). Rule: compute finite observables
   independently of validity; explicit `isfinite` gates; never allow NaN to pass *or* bypass.
3. **49-group bypass**: undefined JUMP/NOOP pairs counted as measurable groups. Rule: a group is
   measurable only if BOTH probe operands have finite, defined observables; undefined pairs are
   tracking failures.
4. **Row-id mismatch**: positive control assigned compact cohort row ids while the model loop used
   original bank rows → scoring the wrong contexts. Rule: single materialized cohort npz for both
   PC and model; assert ids/group mapping; test with excluded rows shifting indices.
5. **Ratio-only drift reporting**: ratios improved mostly because the GT-reset denominator
   improved; free MSE worsened. Rule: absolute free MSE + paired delta + ratio, and a separate
   magnitude criterion.
6. **Cohort bias + PSNR cap** in quality_eval. Rule: representative frozen manifest, uncapped PSNR,
   paired per-clip deltas.
7. **Sampler-step mismatch**: gate hardcoded 1 step, demo used 4. Model behavior differs (JUMP
   vanishes at 4). Rule: certify/demo/report at the deployed sampler steps.

## Bank/data failures

8. **All branches sliced at LEFT onset** → RIGHT/JUMP/NOOP misaligned; LEFT real footage ~0 dx.
   Rule: each branch at its own verified onset; verify full-window mask/telemetry.
9. **Duplicate states** (58 → ~19 distinct) treated as independent. Rule: audit groups, ≥50
   distinct measurable groups, group-aware splits, confirmation banks disjoint from train.
10. **Prefix RIGHT mask collision**: RIGHT branch had no detectable onset; fixed builder rejected
    every state ("no states built"). Rule: scripted NOOP fork pause; onset detector anchors on the
    last all-branch NOOP run; verify onsets all equal at the fork.
11. **Skew tolerance** accepted LEFT at 22 vs others at 20 and took context through LEFT frame 21
    → branches not from the same state. Rule: strict common pre-fork context + fork state
    agreement (x/y/vx/on_ground); reject otherwise.
12. **Loader sidecar filename mismatch** (`bank.npz.frozen.json` written vs `bank.frozen.json`
    checked) → bad SHA accepted. Rule: one helper for sidecar path, tested round-trip.
13. **Pair-cycle reset**: `sample_matched(2)` always returned LEFT/RIGHT at offset 0 and never
    JUMP/NOOP because the pair cycle reset each call. Rule: persistent pair-type state across
    calls; test multi-call allocation.

## Engineering failures

14. **b16 pipeline wrote into the completed clean60k directory** (output collision). Rule: never
    reuse an `out` dir across configs; launch scripts must assert a fresh/unique output and refuse
    to overwrite a different run.
15. **Checkpoint filename mismatch** (`ckpt_015000.pt` expected vs 7-digit `ckpt_0015000.pt`
    written) would have killed every downstream stage. Rule: scripts use the real format or
    `final.pt`; verify step via checkpoint contents.
16. **Checkpoint rotation leak**: `deque(maxlen=3)` never deleted files (~10 GB/run). Rule:
    explicit eviction with `keep_ckpts`; reconstruct on resume.
17. **CSV durability over-engineering**: several rounds of trim/schema-migration heuristics caused
    data loss/corruption (mixed legacy headers, torn rows, quoted newlines). Final design is
    intentionally minimal: append on resume, write header when fresh, append one newline if the
    file lacks one, never rewrite/delete rows; dashboard skips unparseable rows. **Do not
    reintroduce CSV rewriting heuristics.**
18. **Shared worktree/branch collisions** between agents (branch switches in the same checkout,
    lost commits, stashes). Rule: one git worktree per task; shared worktree stays on master.
19. **Stale gate manifest** left beside a new UNEVALUATED report. Rule: write/replace/remove the
    manifest on every exit path.
20. **Demo toggle bug** (`play.py` toggled bits per keydown, no key-up): holds flip and taps stick.
    Rule: latch/hold semantics; test the input state machine.
21. **Review-loop drift**: certification plumbing grew faster than the science; rounds blocked on
    edge cases while the actual LEFT/RIGHT fix waited. Rule: keep the *scientific* critical path
    simple (standalone gate script, minimal loader), and treat certification plumbing as
    secondary; don't let it gate pilot training (only the mandatory long-run launch).

## Scope/process failures

22. **Mac pilot scope creep**: a Mac/M5 pilot (throughput/capacity, auto-commit, R2 kit) consumed
    attention before the goal explicitly said to assume it does not exist. Rule: 3060-only
    decisions; ignore Mac work unless the user re-enables it.
23. **Long-run precondition confusion**: the mandatory 6–10 h run is required, but must not start
    before jump+walking visibly work; plan v2/v3 encode this as a hard launch gate. No fallback
    ("run anyway with best recipe") — remove such fallbacks.
24. **Codex quota**: astra-medium reviews exhausted quota repeatedly; resets exist
    (`codex-reset list/reset`). Current routing: gpt-6.2-sol medium for reviews.
