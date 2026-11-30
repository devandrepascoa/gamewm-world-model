"""Train the goal v9 absolute-latent world model through scripts/detach.sh."""
import argparse
import csv
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
import os
import json
import sys
import math
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch
import yaml

from gamewm.data.native96 import Native96
from gamewm.data.residual96 import Staging, build_pools
from gamewm.models.residual96_codec import manifest_digest, rgb8, rgb_float
from gamewm.models.vae96 import VAE96
from gamewm.models.vae96_world import (
    HISTORY_SIGMA_MAX, HISTORY_SLOTS, KIND, LEGACY_CONDITION, TOKENS, VAEWorld96, encode_frames, latency, loss,
    pad_condition_weight, require_cuda,
)
from gamewm.train.residual96_eval import check_media, fixed_windows, frozen_rollout
from gamewm.train.residual96_runtime import (
    BudgetExpired, RunMonitor, atomic_json,
    atomic_text, csv_row, ensure_csv_columns, recover, run_lock, save_checkpoint,
)
from gamewm.train.vae96_codec_train import RECONSTRUCTION_FLOOR, load_codec
from gamewm.train.vae96_eval import evaluate

BATCH = 32
REPORT_EVERY = 500
WARMUP = 2000
SMOKE_STEPS = 20
GOAL = "2026-11-29_13_two-target-feedback"
HISTORY_CORRUPT_PROB = 0.375
STAGES = ("staging", "codec_encode", "self_forcing", "forward", "backward", "optimizer", "ema")
STEP_COLUMNS = ("step", "loss", "lr", "s_per_step", "active_s_per_step", "temp")
TIMING_COLUMNS = (
    "timing_updates", *(f"{name}_s_per_update" for name in STAGES),
    "host_gap_s_per_update", "duty_wait_s_per_update", "cooldown_wait_s_per_update", "report_wall_s",
    "effective_update_duty", "wall_with_reporting_s_per_update",
)


class StageTimings:
    """GPU stream elapsed times plus blocking host staging, without extra synchronizations."""
    def __init__(self, enabled, cuda):
        self.enabled, self.cuda = enabled, cuda
        self.host = dict.fromkeys(STAGES, 0.0)
        self.events = []

    @contextmanager
    def stage(self, name, *, host=False):
        if not self.enabled:
            yield
        elif host or not self.cuda:
            start = time.monotonic()
            yield
            self.host[name] += time.monotonic() - start
        else:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            yield
            end.record()
            self.events.append((name, start, end))

    def result(self, active):
        for name, start, end in self.events:
            self.host[name] += start.elapsed_time(end) / 1_000
        return {**self.host, "host_gap": max(0.0, active - sum(self.host.values()))}


class WindowPrefetch:
    """Fill one future CPU batch while the other pinned buffer may be in CUDA use."""
    def __init__(self, first, second, worker, length):
        self.slabs = (first, second)
        self.worker, self.length = worker, length
        self.index = 0

    @staticmethod
    def prepare(slab, rng_state, length):
        rng = np.random.default_rng(0)
        rng.bit_generator.state = rng_state
        return slab.fill(0, BATCH, length, rng), rng.bit_generator.state

    def submit(self, rng):
        self.pending = self.worker.submit(self.prepare, self.slabs[self.index],
                                               rng.bit_generator.state, self.length)
        self.index ^= 1

    def take(self, rng, following):
        clips, rng_state = self.pending.result()
        # A checkpoint records consumed windows only, even with a speculative batch pending.
        rng.bit_generator.state = rng_state
        if following:
            self.submit(rng)
        return clips


def learning_rate(step, total):
    if step <= WARMUP:
        return 2e-4 * step / WARMUP
    return 2e-5 + 9e-5 * (1 + math.cos(math.pi * (step - WARMUP) / (total - WARMUP)))


def corrupt_history(frames, generator, *, enabled):
    """Inject one shared pixel sigma per selected window, with independent element noise."""
    first_four = frames[:, :HISTORY_SLOTS]
    if not enabled:
        return first_four, torch.zeros(first_four.shape[:2], device=frames.device)
    selected, uniform = torch.rand((2, len(frames)), device=frames.device, generator=generator)
    sigma = torch.where(selected < HISTORY_CORRUPT_PROB, uniform * HISTORY_SIGMA_MAX, 0.)
    weight = sigma[:, None, None, None, None]
    pixels = rgb_float(first_four)
    noise = torch.randn(pixels.shape, device=pixels.device, generator=generator)
    corrupted = rgb8(pixels + weight * noise)
    return torch.where(weight == 0, first_four, corrupted), sigma[:, None].expand(-1, HISTORY_SLOTS)


@torch.no_grad()
def batch_inputs(clip, codec, generator, timings, *, feedback, corrupt):
    with timings.stage("staging"):
        frames, slots = (t.cuda(non_blocking=True) for t in clip)
    with timings.stage("codec_encode"):
        history, sigma = corrupt_history(frames, generator, enabled=corrupt)
        targets = frames[:, 4:] if feedback else frames[:, 4:5]
        encoded = encode_frames(codec, torch.cat((history, targets), dim=1))
    return encoded, slots, sigma


@torch.no_grad()
def encode_feedback(codec, estimate):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pixels = codec.decode(estimate)
        return codec.encode(pixels)


def backward_targets(model, codec, encoded, slots, sigma, timings, *, feedback, generator=None):
    history = encoded[:, :4]
    with timings.stage("forward"):
        first = loss(model, history, encoded[:, 4], slots[:, :5], generator,
                     history_sigma=sigma, return_estimate=feedback)
    if not feedback:
        with timings.stage("backward"):
            first.backward()
        return first.detach()

    first, estimate = first
    with timings.stage("backward"):
        (0.5 * first).backward()
    # Release pass one's graph before constructing pass two. The estimate is detached.
    first_value = first.detach()
    del first
    with timings.stage("codec_encode"):
        shifted = torch.cat((history[:, 1:], encode_feedback(codec, estimate)[:, None]), dim=1)
        shifted_sigma = torch.cat((sigma[:, 1:], torch.zeros_like(sigma[:, :1])), dim=1)
    with timings.stage("forward"):
        second = loss(model, shifted, encoded[:, 5], slots[:, 1:6], generator, history_sigma=shifted_sigma)
    with timings.stage("backward"):
        (0.5 * second).backward()
    return 0.5 * (first_value + second.detach())


def restore_optimizer(optimizer, state, condition_weight):
    optimizer.load_state_dict(state)
    if condition_weight is None:
        return
    for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
        moment = optimizer.state[condition_weight].get(name)
        if moment is not None and moment.shape == (condition_weight.shape[0], LEGACY_CONDITION):
            optimizer.state[condition_weight][name] = torch.nn.functional.pad(moment, (0, HISTORY_SLOTS))


class Trainer:
    def __init__(self, staging, codec, guard, seed, *, length, feedback, corrupt):
        self.staging, self.codec, self.guard = staging, codec, guard
        self.length, self.feedback, self.corrupt = length, feedback, corrupt
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.model = VAEWorld96().cuda()
        # Sampling always runs under no_grad. Keep FP32 leaves eligible for the
        # autocast weight cache across the seven EMA denoises.
        self.ema = deepcopy(self.model).eval()
        device = next(self.model.parameters()).device
        self.history_rng = torch.Generator(device=device).manual_seed(seed + 77191)
        self.parameters = list(self.model.parameters())
        self.ema_parameters = list(self.ema.parameters())
        self.opt = torch.optim.AdamW(self.parameters, betas=(0.9, 0.999), weight_decay=0.01, fused=True)

    def rng_state(self):
        return {"numpy_rng": self.rng.bit_generator.state, "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(), "history_rng": self.history_rng.get_state()}

    def restore_rng(self, state):
        self.rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        if "history_rng" in state:
            self.history_rng.set_state(state["history_rng"])

    def update(self, lr, *, measure=False, prefetch=None, following=False):
        timings = StageTimings(measure, self.parameters[0].is_cuda)
        before = time.monotonic()
        with self.guard.burst():
            active = time.monotonic()
            self.opt.zero_grad(set_to_none=True)
            for group in self.opt.param_groups:
                group["lr"] = lr
            with timings.stage("staging", host=True):
                clips = (prefetch.take(self.rng, following) if prefetch is not None
                         else self.staging.fill(0, BATCH, self.length, self.rng))
            encoded, slots, sigma = batch_inputs(
                clips, self.codec, self.history_rng, timings, feedback=self.feedback, corrupt=self.corrupt)
            value = backward_targets(self.model, self.codec, encoded, slots, sigma, timings,
                                     feedback=self.feedback)
            with timings.stage("optimizer"):
                torch.nn.utils.clip_grad_norm_(self.parameters, 1.0, error_if_nonfinite=True)
                self.opt.step()
            with timings.stage("ema"), torch.no_grad():
                # Match the training kernel without changing the profiled EMA at LR zero.
                source = self.parameters if lr else self.ema_parameters
                torch._foreach_lerp_(self.ema_parameters, source, 0.001)
            scalar = value.item()
            self.opt.zero_grad(set_to_none=True)
        end = time.monotonic()
        measured = timings.result(end - active) if measure else {}
        return scalar, end - active, end - before, measured


def profile(trainer, windows, clip, args, payload, start_step, total, cutoff):
    guard = trainer.guard
    state = trainer.rng_state()
    torch.cuda.reset_peak_memory_stats()
    warm_start = time.monotonic()
    i = 0
    while i < 5 or time.monotonic() - warm_start < args.profile_seconds:
        trainer.update(lr=0.0)
        i += 1
    measured = [trainer.update(lr=0.0)[1:3] for _ in range(10)]
    active, update_wall = map(statistics.mean, zip(*measured))
    results = {"active_s_per_update": active, "wall_s_per_update": update_wall}
    print(json.dumps({**results, **guard.memory()}), flush=True)
    with TemporaryDirectory(prefix=".preflight-", dir=args.out) as staging:
        temp = Path(staging)
        t0 = time.monotonic()
        evaluate(trainer.ema, trainer.codec, windows, clip, temp, start_step, guard)
        save_checkpoint(temp / "timing.pt", payload())
        results["report_s_per_500"] = time.monotonic() - t0
    results["wall_s_per_update_with_reporting"] = update_wall + results["report_s_per_500"] / REPORT_EVERY
    results.update(latency(trainer.ema, trainer.codec, clip[0][:, :4].cuda(), clip[1][:, :5].cuda(), guard))
    available = max(0, cutoff - time.time())
    projected = start_step + int(available / results["wall_s_per_update_with_reporting"])
    results.update(guard.memory(), projected_updates=projected, required_updates=total,
                   max_sampled_temp_c=guard.max_temperature, parameters=sum(p.numel() for p in trainer.parameters),
                   tokens_per_prediction=TOKENS)
    print(json.dumps(results), flush=True)
    guard.check()
    if projected < total:
        if getattr(args, "force", False) or os.environ.get("VAE96_FORCE") == "1":
            # the operator overrode the throughput guard: keep the measurement loudly in the log, admit
            # the run on the deadline instead of the step count.
            print(json.dumps({"stage": "preflight_override", "projected": projected, "requested": total}),
                  flush=True)
            total = projected
        else:
            raise RuntimeError(f"Goal v9 deadline preflight refused launch: projected {projected:,} "
                               f"updates at measured throughput, requires {total:,}")
    trainer.opt.state.clear()
    trainer.restore_rng(state)
    return results


def reported_steps(out):
    path = out / "metrics.csv"
    if not path.is_file():
        return set()
    with path.open(newline="") as stream:
        return {int(row["step"]) for row in csv.DictReader(stream) if row.get("step")}


PROCESS_LOG_ROTATE_BYTES = 16 * 1024 * 1024
RUN_ARTIFACTS = (
    ".lock", "latest.pt", "config.yaml", "log.csv", "metrics.csv", "runtime.json",
    "manifest.json", "codec_report.json", "pool_audit.json", "profile.json", "resume_profile.json",
)


def configure_process_log(path, out, codec_path=None):
    if path is None:
        return
    artifacts = [out / name for name in RUN_ARTIFACTS]
    artifacts += [artifact.with_suffix(artifact.suffix + ".tmp") for artifact in artifacts]
    if codec_path is not None:
        artifacts.append(codec_path)
    samples = (out / "samples").resolve()

    def check_destination(destination):
        resolved = destination.resolve()
        exists = destination.exists()
        if resolved.is_relative_to(samples) or any(
            resolved == artifact.resolve() or (exists and artifact.exists() and destination.samefile(artifact))
            for artifact in artifacts
        ):
            raise ValueError(f"Process log would overwrite a run artifact: {destination}")

    check_destination(path)
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        size = 0
    if size >= PROCESS_LOG_ROTATE_BYTES:
        backup = path.with_name(path.name + ".1")
        check_destination(backup)
        path.replace(backup)
    with path.open("a", buffering=1) as stream:
        message = f"detached pid {os.getpid()} log {path}"
        print(message, file=stream, flush=True)
        print(message, flush=True)
        sys.stderr.flush()
        os.dup2(stream.fileno(), 1)
        os.dup2(stream.fileno(), 2)


def train(args):
    out = args.out
    state = torch.load(out / "latest.pt", map_location="cpu", weights_only=True) if args.resume else None
    if state and (state["kind"] != KIND or state["smoke"]):
        raise ValueError("Resume requires a campaign checkpoint from goal v9")
    start_time = time.time()
    total = state["steps"] if state else args.steps
    deadline = state["deadline"] if state else start_time + args.hours * 3600
    step = state["step"] if state else 0
    final_report_only = state is not None and step == total
    cutoff = deadline - (1800 if not args.smoke and not final_report_only else 0)
    control = state["gt_history_only"] if state else args.gt_history_only
    requested_feedback = args.feedback_frac
    feedback_frac = state.get("feedback_frac") if state else None
    if feedback_frac is not None and requested_feedback not in (None, feedback_frac):
        # An intentional recipe switch is allowed only through the explicit operator override, so a
        # plain resume can never silently change training. --force is that override.
        if not getattr(args, "force", False):
            raise ValueError("Resume preserves the checkpoint feedback fraction "
                             "(pass --force to override deliberately)")
        print(json.dumps({"stage": "feedback_override", "checkpoint": feedback_frac,
                          "requested": requested_feedback}), flush=True)
        feedback_frac = requested_feedback   # actually apply the override, not just admit it
    if feedback_frac is None:
        feedback_frac = (0.0 if control else 1.0) if requested_feedback is None else requested_feedback
    if control and feedback_frac:
        raise ValueError("The clean GT-history-only control requires zero feedback")
    # The comparison control shares the production window pool and uses its first target.
    length = 5 if control else 6
    ds = Native96(root=args.root)
    manifest = manifest_digest(ds)
    if state and state["manifest_sha256"] != manifest:
        raise ValueError("Native manifest differs from the goal v9 checkpoint")
    if state and (step > total or (final_report_only and step in reported_steps(out))):
        raise ValueError("The checkpoint already reached its update budget and completed reporting")
    if state:
        codec = VAE96().eval().requires_grad_(False)
        codec.load_state_dict(state["codec"])
        codec_report, codec_step = state["codec_report"], state["codec_step"]
    else:
        codec, saved = load_codec(args.codec, manifest)
        codec_report, codec_step = saved["self_test"], saved["step"]
        if not args.smoke:
            pooled, fifth = codec_report["reconstruction_psnr"], codec_report["frame_psnr"][4]
            if saved["smoke"] or not all(
                math.isfinite(score) and score >= RECONSTRUCTION_FLOOR for score in (pooled, fifth)
            ):
                raise ValueError(
                    f"Production requires a non-smoke codec passing the mirrored Native96 test/valid RGB8 "
                    f"self-test at {RECONSTRUCTION_FLOOR:.1f} dB pooled and frame five "
                    f"(got {pooled:.2f}, {fifth:.2f} dB; smoke={saved['smoke']})."
                )
    heldout = Native96("test", "train", root=ds.root)
    validation = Native96("train", "val", root=ds.root)
    pools, audit = build_pools(ds, lengths=(length,))
    windows, clip = fixed_windows(validation), frozen_rollout(heldout)

    with RunMonitor(cutoff) as guard:
        with guard.burst():
            codec = codec.cuda()
        with guard.burst():
            trainer = Trainer(Staging(ds, pools, BATCH, max_length=length), codec, guard, args.seed,
                              length=length, feedback=bool(feedback_frac), corrupt=not control)
        if state:
            trainer.model.load_state_dict(pad_condition_weight(state["model"]))
            trainer.ema.load_state_dict(pad_condition_weight(state["ema"]))
            trainer.restore_rng(state)

        def payload():
            return {
                "kind": KIND, "step": step, "steps": total, "deadline": deadline, "smoke": args.smoke,
                "manifest_sha256": manifest, "gt_history_only": control, "codec": codec.state_dict(),
                "feedback_frac": feedback_frac,
                "codec_report": codec_report, "codec_step": codec_step,
                "model": trainer.model.state_dict(), "ema": trainer.ema.state_dict(),
                "optimizer": trainer.opt.state_dict(), **trainer.rng_state(),
            }

        if final_report_only:
            timing = json.loads((out / "profile.json").read_text())
        else:
            # Preserve the final evaluation reserve when forecasting optimizer steps.
            forecast_cutoff = min(cutoff, deadline - 3600 + time.time() - start_time) if not args.smoke else cutoff
            if getattr(args, "skip_preflight", False):
                timing = {"skipped_preflight": True, "parameters": sum(p.numel() for p in trainer.parameters),
                          "tokens_per_prediction": TOKENS}
                print(json.dumps(timing), flush=True)
            else:
                timing = profile(trainer, windows, clip, args, payload, step, total, forecast_cutoff)
            print(json.dumps({"native_pool_audit": audit, "codec": codec_report, "frozen_rollout": clip[2],
                              "goal": GOAL, "feedback_frac": feedback_frac}),
                  flush=True)
        if state:
            restore_optimizer(trainer.opt, state["optimizer"],
                              trainer.model.condition[0].weight)
            recover(out, step)
            del state
        else:
            atomic_text(out / "config.yaml", yaml.safe_dump({
                "goal": GOAL, "model": KIND,
                "params": timing["parameters"], "tokens": TOKENS, "deadline": deadline, "manifest_sha256": manifest,
                "data": {"context": 4, "target": 1 + int(feedback_frac), "root": str(ds.data), "frozen_rollout": clip[2]},
                "train": {"steps": total, "batch_size": BATCH, "accumulation": 1, "smoke": args.smoke,
                          "gt_history_only": control, "feedback_frac": feedback_frac},
            }))
            atomic_json(out / "codec_report.json", {"step": codec_step, **codec_report})
            atomic_text(out / "manifest.json", (ds.data / "manifest.json").read_text())
        if not final_report_only:
            atomic_json(out / "pool_audit.json", audit)
            atomic_json(out / ("resume_profile.json" if args.resume else "profile.json"), timing)

        active_times, wall_times = deque(maxlen=REPORT_EVERY), deque(maxlen=REPORT_EVERY)
        timing_window = []
        window_active = window_wall = 0.0
        log_path = out / "log.csv"
        columns = ensure_csv_columns(log_path, STEP_COLUMNS + TIMING_COLUMNS)
        loss_value = 0.0

        def runtime():
            memory = guard.memory()
            atomic_json(out / "runtime.json", {
                "step": step, "ts": time.time(), "total_steps": total, "loss": loss_value,
                "s_per_step": statistics.mean(wall_times) if wall_times else timing.get("wall_s_per_update_with_reporting"),
                "active_s_per_step": statistics.mean(active_times) if active_times else timing.get("active_s_per_update"),
                **guard.telemetry(),
                "feedback_frac": feedback_frac,
                "duty_wait_s": 0.0, "thermal_wait_s": 0.0,
                "mem_used_mb": torch.cuda.memory_allocated() // 2**20,
                "mem_reserved_mb": memory["peak_reserved_mib"], **memory,
            })

        def report(before_publish=None):
            metrics = evaluate(trainer.ema, codec, windows, clip, out, step, guard)
            metrics_path = out / "metrics.csv"
            csv_row(metrics_path, metrics, ensure_csv_columns(metrics_path, metrics))
            runtime()
            print(json.dumps(metrics), flush=True)
            save_checkpoint(out / "latest.pt", payload(), before_publish=before_publish)

        try:
            if (step % REPORT_EVERY == 0 or step == total) and step not in reported_steps(out):
                report()
            if step < total:
                with ThreadPoolExecutor(max_workers=1, thread_name_prefix="native96-staging") as worker:
                    prefetch = WindowPrefetch(
                        trainer.staging, Staging(ds, pools, BATCH, max_length=length), worker, length)
                    window_started = time.monotonic()
                    prefetch.submit(trainer.rng)
                    while step < total:
                        lr = learning_rate(step + 1, total)
                        loss_value, active, wall, measured = trainer.update(
                            lr, measure=True, prefetch=prefetch, following=step + 1 < total)
                        step += 1
                        active_times.append(active)
                        wall_times.append(wall)
                        timing_window.append(measured)
                        window_active += active
                        window_wall += wall
                        row = {"step": step, "loss": loss_value, "lr": lr, "s_per_step": wall,
                               "active_s_per_step": active, "temp": guard.temperature}
                        if step % REPORT_EVERY == 0 or step == total:
                            start = time.monotonic()
                            def append_timing_row():
                                now = time.monotonic()
                                row.update({f"{name}_s_per_update": statistics.mean(t[name] for t in timing_window)
                                            for name in timing_window[0]})
                                row.update(timing_updates=len(timing_window), report_wall_s=now - start,
                                           effective_update_duty=window_active / window_wall,
                                           wall_with_reporting_s_per_update=(now - window_started) / len(timing_window),
                                           duty_wait_s_per_update=0.0, cooldown_wait_s_per_update=0.0)
                                timing_window.clear()
                                csv_row(log_path, row, columns)

                            try:
                                report(before_publish=append_timing_row)
                            finally:
                                if timing_window:
                                    append_timing_row()
                            window_active = window_wall = 0.0
                            window_started = time.monotonic()
                        else:
                            csv_row(log_path, row, columns)
                            if step % 25 == 0:
                                runtime()
            guard.check()
        except BudgetExpired:
            # Preserve optimizer/RNG state at the last acknowledged update.
            save_checkpoint(out / "latest.pt", payload())
            runtime()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--root", type=Path, help="repository/data parent used by Native96")
    parser.add_argument("--codec", type=Path, help="frozen, calibrated VAE codec with matching manifest")
    parser.add_argument("--gt-history-only", action="store_true",
                        help="matched stability control using clean GT context throughout")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--feedback-frac", type=float, choices=(0.0, 1.0),
                        help="1 for production, 0 for the matched one-target ablation")
    parser.add_argument("--process-log", type=Path, help="append after run admission, rotating at 16 MiB on start")
    parser.add_argument("--smoke", action="store_true", help=f"run {SMOKE_STEPS} updates and dashboard reports")
    parser.add_argument("--hours", type=float, help="dynamics budget from 44 through 72 hours")
    parser.add_argument("--steps", type=int, help="minimum optimizer updates the campaign must fit")
    parser.add_argument("--profile-seconds", type=float, help="minimum sustained preflight warmup")
    parser.add_argument("--seed", type=int, default=808)
    parser.add_argument("--skip-preflight", action="store_true",
                        help="skip the throughput profile entirely and start logging immediately; the "
                             "wall-clock deadline still ends the run")
    parser.add_argument("--force", action="store_true",
                        help="operator override: admit the run on the wall-clock deadline even when the "
                             "measured throughput projects fewer updates than --steps")
    args = parser.parse_args()
    if args.resume and (args.gt_history_only or any(x is not None for x in (args.codec, args.hours, args.steps))):
        parser.error("resume preserves the checkpoint codec, deadline and update count")
    if not args.resume and args.codec is None:
        parser.error("a fresh run requires --codec")
    if args.smoke and (args.resume or args.hours is not None or args.steps is not None):
        parser.error(f"--smoke uses a fresh {SMOKE_STEPS}-update run")
    args.hours = 1 if args.smoke else (44 if args.hours is None else args.hours)
    if not args.smoke and not 44 <= args.hours <= 72:
        parser.error("--hours must be between 44 and 72")
    if args.steps is not None and args.steps <= WARMUP:
        parser.error("--steps must exceed the full 2,000-update warmup")
    if args.steps is None:
        args.steps = SMOKE_STEPS if args.smoke else round(270_000 + (args.hours - 44) * 155_000 / 24)
    if args.profile_seconds is None:
        args.profile_seconds = 5 if args.smoke else 120
    if not math.isfinite(args.profile_seconds) or args.profile_seconds < (0 if args.smoke else 120):
        parser.error("campaign profiling requires at least 120 seconds of sustained warmup")
    def run():
        require_cuda()
        check_media()
        train(args)

    try:
        with run_lock(args.out, args.resume):
            configure_process_log(args.process_log, args.out, args.codec)
            try:
                run()
            except (RuntimeError, ValueError, OSError) as exc:
                if args.process_log is None:
                    raise
                print(f"Goal v9: {exc}", file=sys.stderr, flush=True)
                raise SystemExit(1) from exc
    except torch.OutOfMemoryError as exc:
        mib = torch.cuda.max_memory_reserved() / 2**20
        raise SystemExit(f"Goal v9 ran out of CUDA memory at {mib:.1f} MiB reserved. Batch 32 is required.") from exc
    except (RuntimeError, ValueError, OSError) as exc:
        raise SystemExit(f"Goal v9: {exc}") from exc


if __name__ == "__main__":
    main()
