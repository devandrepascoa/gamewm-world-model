"""Train the goal v8 residual world model through scripts/detach.sh."""
import argparse
import csv
from collections import deque
from copy import deepcopy
import json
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
from gamewm.models.residual96_codec import ResidualCodec, fit_codec, manifest_digest, rgb8, rgb_float, self_test
from gamewm.models.residual96_world import KIND, PARAMETERS, ResidualWorld96, latency, loss, next_frame, require_cuda
from gamewm.train.residual96_eval import check_media, evaluate, fixed_windows, frozen_rollout
from gamewm.train.residual96_runtime import (
    BudgetExpired, DUTY, ThermalGuard, ThermalStop, atomic_json, atomic_text, csv_row, recover,
    run_lock, save_checkpoint,
)

BATCH = 32
REPORT_EVERY = 500
WARMUP = 2000
EARLY = ((26, 6, 0, 0), (25, 7, 0, 0), (26, 6, 0, 0), (25, 7, 0, 0), (26, 6, 0, 0))
LATE = ((19, 7, 4, 2), (19, 6, 5, 2), (19, 6, 5, 2), (19, 7, 5, 1), (20, 6, 5, 1))


def learning_rate(step, total):
    if step <= WARMUP:
        return 2e-4 * step / WARMUP
    return 2e-5 + 9e-5 * (1 + math.cos(math.pi * (step - WARMUP) / (total - WARMUP)))


@torch.no_grad()
def batch_inputs(staging, rng, ema, codec, counts):
    clean, corrupt, one, two = counts
    frames, slots = staging.clip(0, clean + corrupt, 5, rng)
    history, targets, actions = frames[:, :4], [frames[:, 4]], [slots]
    pixels = rgb_float(history[clean:, -2:])
    history[clean:, -2:] = rgb8(pixels + torch.randn_like(pixels) * 0.02)
    histories = [history]
    if one + two:
        six, six_slots = staging.clip(clean + corrupt, one, 6, rng)
        seven, seven_slots = staging.clip(clean + corrupt + one, two, 7, rng)
        seeds = torch.cat((six[:, :4], seven[:, :4]))
        initial = torch.cat((six_slots[:, :5], seven_slots[:, :5]))
        first = next_frame(ema, codec, seeds, initial)
        shifted = torch.cat((seeds[:, 1:], first[:, None]), dim=1)
        second = next_frame(ema, codec, shifted[one:], seven_slots[:, 1:6])
        histories.extend((shifted[:one], torch.cat((shifted[one:, 1:], second[:, None]), dim=1)))
        targets.extend((six[:, 5], seven[:, 6]))
        actions.extend((six_slots[:, 1:6], seven_slots[:, 2:7]))
    return tuple(map(torch.cat, (histories, targets, actions)))


class Trainer:
    def __init__(self, staging, codec, guard, seed):
        self.staging, self.codec, self.guard = staging, codec, guard
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.model = ResidualWorld96().cuda()
        # Sampling always runs under no_grad. Keep FP32 leaves eligible for the
        # autocast weight cache across the seven EMA denoises.
        self.ema = deepcopy(self.model).eval()
        self.parameters = list(self.model.parameters())
        self.ema_parameters = list(self.ema.parameters())
        self.opt = torch.optim.AdamW(self.parameters, betas=(0.9, 0.999), weight_decay=0.01, fused=True)

    def rng_state(self):
        return {"numpy_rng": self.rng.bit_generator.state, "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state()}

    def restore_rng(self, state):
        self.rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])

    def update(self, counts, lr):
        before = time.monotonic()
        with self.guard.burst():
            active = time.monotonic()
            self.opt.zero_grad(set_to_none=True)
            for group in self.opt.param_groups:
                group["lr"] = lr
            history, target, slots = batch_inputs(self.staging, self.rng, self.ema, self.codec, counts)
            value = loss(self.model, self.codec, history, target, slots)
            value.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters, 1.0, error_if_nonfinite=True)
            self.opt.step()
            if lr:
                with torch.no_grad():
                    torch._foreach_lerp_(self.ema_parameters, self.parameters, 0.001)
            else:
                # Match the training kernel without changing the profiled EMA.
                with torch.no_grad():
                    torch._foreach_lerp_(self.ema_parameters, self.ema_parameters, 0.001)
            scalar = value.item()
            self.opt.zero_grad(set_to_none=True)
        end = time.monotonic()
        return scalar, end - active, end - before


def profile(trainer, windows, clip, args, payload, start_step, total, cutoff):
    guard = trainer.guard
    state = trainer.rng_state()
    torch.cuda.reset_peak_memory_stats()
    # Bring kernels, AdamW state and the thermal guard up to steady load with the late mix.
    warm_start = time.monotonic()
    i = 0
    while i < len(LATE) or time.monotonic() - warm_start < args.profile_seconds:
        trainer.update(LATE[i % len(LATE)], lr=0.0)
        i += 1
    results = {}
    for label, counts in (("early", EARLY), ("late", LATE)):
        waits = guard.duty_wait, guard.cooldown_wait
        measured = [trainer.update(row, lr=0.0)[1:] for row in counts * 2]
        results[f"{label}_active_s_per_update"], results[f"{label}_wall_s_per_update"] = map(
            statistics.mean, zip(*measured))
        results[f"{label}_duty_s_per_update"] = (guard.duty_wait - waits[0]) / len(measured)
        results[f"{label}_cooldown_s_per_update"] = (guard.cooldown_wait - waits[1]) / len(measured)
    remaining = total - start_step
    early_remaining = max(total // 5 - start_step, 0)
    early_share = early_remaining / max(remaining, 1)
    results["active_s_per_update"] = (early_share * results["early_active_s_per_update"]
                                     + (1 - early_share) * results["late_active_s_per_update"])
    update_wall = (early_share * results["early_wall_s_per_update"]
                   + (1 - early_share) * results["late_wall_s_per_update"])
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
                   max_sampled_temp_c=guard.max_temperature, parameters=PARAMETERS)
    print(json.dumps(results), flush=True)
    guard.check()
    if projected < total:
        raise RuntimeError(f"Goal v8 deadline preflight refused launch: projected {projected:,} "
                           f"updates at measured throughput, requires {total:,}")
    trainer.opt.state.clear()
    trainer.restore_rng(state)
    return results


def train(args):
    out = args.out
    state = torch.load(out / "latest.pt", map_location="cpu", weights_only=True) if args.resume else None
    if state and (state["kind"] != KIND or state["smoke"]):
        raise ValueError("Resume requires a campaign checkpoint from goal v8")
    start_time = time.time()
    total = state["steps"] if state else args.steps
    deadline = state["deadline"] if state else start_time + args.hours * 3600
    cutoff = deadline - (1800 if not args.smoke else 0)
    step = state["step"] if state else 0
    ds = Native96(root=args.root)
    manifest = manifest_digest(ds)
    if state and state["manifest_sha256"] != manifest:
        raise ValueError("Native manifest differs from the goal v8 checkpoint")
    if state and step >= total:
        raise ValueError("The checkpoint already reached its update budget")
    heldout = Native96("test", "train", root=ds.root)
    validation = Native96("train", "val", root=ds.root)
    pools, audit = build_pools(ds)
    windows, clip = fixed_windows(validation), frozen_rollout(heldout)
    if state:
        codec, pairs = ResidualCodec(**state["codec"]), state["fit_pairs"]
    elif args.codec:
        saved = torch.load(args.codec, map_location="cpu", weights_only=True)
        if saved["manifest_sha256"] != manifest:
            raise ValueError("Fitted residual codec belongs to a different native data manifest")
        codec, pairs = ResidualCodec(**saved["codec"]), saved["fit_pairs"]
    else:
        codec, pairs = fit_codec(ds)

    with ThermalGuard(cutoff) as guard:
        guard.before()
        codec = codec.cuda()
        codec_report = {"fit_pairs": pairs, **self_test(codec, heldout)}
        trainer = Trainer(Staging(ds, pools, BATCH), codec, guard, args.seed)
        if state:
            trainer.model.load_state_dict(state["model"])
            trainer.ema.load_state_dict(state["ema"])
            trainer.restore_rng(state)

        def payload():
            return {
                "kind": KIND, "step": step, "steps": total, "deadline": deadline, "smoke": args.smoke,
                "manifest_sha256": manifest, "codec": codec.state_dict(), "fit_pairs": pairs,
                "model": trainer.model.state_dict(), "ema": trainer.ema.state_dict(),
                "optimizer": trainer.opt.state_dict(), **trainer.rng_state(),
            }

        # Preserve at least half an hour for final evaluation and charge preflight
        # against at least half an hour of the original hour-long reserve.
        forecast_cutoff = min(cutoff, deadline - 3600 + time.time() - start_time) if not args.smoke else cutoff
        timing = profile(trainer, windows, clip, args, payload, step, total, forecast_cutoff)
        print(json.dumps({"native_pool_audit": audit, "codec": codec_report, "frozen_rollout": clip[2]}),
              flush=True)
        if state:
            trainer.opt.load_state_dict(state["optimizer"])
            recover(out, step)
            del state
        else:
            atomic_text(out / "config.yaml", yaml.safe_dump({
                "goal": "2026-11-29_08_residual-world", "model": KIND,
                "params": PARAMETERS, "deadline": deadline, "manifest_sha256": manifest,
                "data": {"context": 4, "target": 1, "root": str(ds.data), "frozen_rollout": clip[2]},
                "train": {"steps": total, "batch_size": BATCH, "accumulation": 1, "smoke": args.smoke},
            }))
            save_checkpoint(out / "codec.pt", {
                "codec": codec.state_dict(), "manifest_sha256": manifest, "fit_pairs": pairs,
                "self_test": codec_report,
            })
            atomic_text(out / "manifest.json", (ds.data / "manifest.json").read_text())
            atomic_json(out / "pool_audit.json", audit)
        atomic_json(out / ("resume_profile.json" if args.resume else "profile.json"), timing)

        active_times, wall_times = deque(maxlen=REPORT_EVERY), deque(maxlen=REPORT_EVERY)
        loss_value = 0.0

        def runtime():
            memory = guard.memory()
            atomic_json(out / "runtime.json", {
                "step": step, "ts": time.time(), "total_steps": total, "loss": loss_value,
                "s_per_step": statistics.mean(wall_times) if wall_times else timing["wall_s_per_update_with_reporting"],
                "active_s_per_step": statistics.mean(active_times) if active_times else timing["active_s_per_update"],
                "temp": guard.temperature, "max_sampled_temp": guard.max_temperature,
                "duty_wait_s": guard.duty_wait, "thermal_wait_s": guard.cooldown_wait,
                "mem_used_mb": torch.cuda.memory_allocated() // 2**20,
                "mem_reserved_mb": memory["peak_reserved_mib"], **memory,
            })

        def report():
            metrics = evaluate(trainer.ema, codec, windows, clip, out, step, guard)
            csv_row(out / "metrics.csv", metrics)
            save_checkpoint(out / "latest.pt", payload())
            runtime()
            print(json.dumps(metrics), flush=True)

        try:
            metrics_steps = set()
            if (out / "metrics.csv").is_file():
                with (out / "metrics.csv").open(newline="") as stream:
                    metrics_steps = {int(row["step"]) for row in csv.DictReader(stream)}
            if step % REPORT_EVERY == 0 and step not in metrics_steps:
                report()
            while step < total:
                lr = learning_rate(step + 1, total)
                schedule = EARLY if step < total // 5 else LATE
                loss_value, active, wall = trainer.update(schedule[step % len(schedule)], lr)
                step += 1
                active_times.append(active)
                wall_times.append(wall)
                csv_row(out / "log.csv", {
                    "step": step, "loss": loss_value, "lr": lr, "s_per_step": wall,
                    "active_s_per_step": active, "temp": guard.temperature,
                })
                if step % REPORT_EVERY == 0 or step == total:
                    report()
                elif step % 25 == 0:
                    runtime()
            guard.check()
        except (BudgetExpired, ThermalStop):
            # Preserve optimizer/RNG state at the last acknowledged update.
            save_checkpoint(out / "latest.pt", payload())
            runtime()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--root", type=Path, help="repository/data parent used by Native96")
    parser.add_argument("--codec", type=Path, help="pre-fitted goal v8 codec with matching manifest")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="run 20 updates and dashboard reports")
    parser.add_argument("--hours", type=float, help="campaign budget from 48 through 72 hours")
    parser.add_argument("--steps", type=int, help="minimum optimizer updates the campaign must fit")
    parser.add_argument("--profile-seconds", type=float, help="minimum sustained preflight warmup")
    parser.add_argument("--seed", type=int, default=808)
    args = parser.parse_args()
    if args.resume and any(x is not None for x in (args.codec, args.hours, args.steps)):
        parser.error("resume preserves the checkpoint codec, deadline and update count")
    if args.smoke and (args.resume or args.hours is not None or args.steps is not None):
        parser.error("--smoke uses a fresh 20-update run")
    args.hours = 1 if args.smoke else (48 if args.hours is None else args.hours)
    if not args.smoke and not 48 <= args.hours <= 72:
        parser.error("--hours must be between 48 and 72")
    if args.steps is not None and args.steps <= WARMUP:
        parser.error("--steps must exceed the full 2,000-update warmup")
    if args.steps is None:
        args.steps = 20 if args.smoke else round(264_000 + (args.hours - 48) * 136_000 / 24)
    if args.profile_seconds is None:
        args.profile_seconds = 5 if args.smoke else 120
    if not math.isfinite(args.profile_seconds) or args.profile_seconds < (0 if args.smoke else 120):
        parser.error("campaign profiling requires at least 120 seconds of sustained warmup")
    try:
        require_cuda()
        check_media()
        with run_lock(args.out, args.resume):
            train(args)
    except torch.OutOfMemoryError as exc:
        mib = torch.cuda.max_memory_reserved() / 2**20
        raise SystemExit(f"Goal v8 ran out of CUDA memory at {mib:.1f} MiB reserved. Batch 32 is required.") from exc
    except (RuntimeError, ValueError, OSError) as exc:
        raise SystemExit(f"Goal v8: {exc}") from exc


if __name__ == "__main__":
    main()
