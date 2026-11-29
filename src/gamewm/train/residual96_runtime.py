"""Run deadlines, passive GPU monitoring and checkpoint bookkeeping."""
import csv
import ctypes
import fcntl
import json
import re
import sys
import threading
import time
from contextlib import contextmanager

import torch

# Driver and firmware own temperature protection. Samples here are telemetry only.
# The RTX 3060 Laptop's driver throttle region is around 87 °C on this host.
# Use this value only as a warning fallback when NVML clock reasons are unavailable.
THROTTLE_WARNING_FALLBACK_C = 87
THERMAL_CLOCK_REASONS = {0x20: "SW thermal slowdown", 0x40: "HW thermal slowdown"}
CLOCK_REASON_QUERIES = ("nvmlDeviceGetCurrentClocksEventReasons",
                       "nvmlDeviceGetCurrentClocksThrottleReasons")


class BudgetExpired(RuntimeError):
    pass


class Memory(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in ("total", "free", "used")]


class RunMonitor:
    """Observe GPU telemetry independently of deadline enforcement and training."""

    def __init__(self, deadline):
        self.deadline = deadline
        self.temperature = self.max_temperature = None
        self.device_peak = None
        self.thermal_warning = self.temperature_error = self.memory_error = None
        self.clock_reasons = None
        self.active_warning = None
        self.stop = threading.Event()
        self.thread = None
        self.nvml_initialized = False

    def call(self, name, *args):
        try:
            query = getattr(self.nvml, name)
        except AttributeError as exc:
            raise RuntimeError(f"NVML {name} is unavailable") from exc
        status = query(*args)
        if status:
            raise RuntimeError(f"NVML {name} failed with status {status}")

    def temperature_unavailable(self, exc):
        self.temperature_error = str(exc)
        self.temperature = None
        print(f"WARNING: GPU temperature telemetry unavailable: {exc}. Training continues.",
              file=sys.stderr, flush=True)

    def current_clock_reasons(self):
        reasons = ctypes.c_ulonglong()
        for query in CLOCK_REASON_QUERIES:
            try:
                self.call(query, self.handle, ctypes.byref(reasons))
            except RuntimeError:
                continue
            return reasons.value
        return None

    def sample_temperature(self):
        temperature = ctypes.c_uint()
        try:
            self.call("nvmlDeviceGetTemperature", self.handle, 0, ctypes.byref(temperature))
        except RuntimeError as exc:
            self.temperature_unavailable(exc)
            return

        value = temperature.value
        self.max_temperature = value if self.max_temperature is None else max(self.max_temperature, value)
        self.temperature = value
        self.clock_reasons = self.current_clock_reasons()
        reason = None
        if self.clock_reasons is not None:
            reason = ", ".join(name for bit, name in THERMAL_CLOCK_REASONS.items() if self.clock_reasons & bit)
        elif value >= THROTTLE_WARNING_FALLBACK_C:
            reason = f"clock reasons unavailable, at or above the {THROTTLE_WARNING_FALLBACK_C} °C warning reference"
        if reason and reason != self.active_warning:
            self.thermal_warning = f"WARNING: NVIDIA GPU at {value} °C: {reason}. Training continues."
            print(self.thermal_warning, file=sys.stderr, flush=True)
        self.active_warning = reason

    def sample(self):
        if self.temperature_error is None:
            self.sample_temperature()
        if self.memory_error is None:
            memory = Memory()
            try:
                self.call("nvmlDeviceGetMemoryInfo", self.handle, ctypes.byref(memory))
            except RuntimeError as exc:
                self.memory_error = str(exc)
                print(f"WARNING: GPU memory telemetry unavailable: {exc}. Training continues.",
                      file=sys.stderr, flush=True)
            else:
                self.device_peak = max(self.device_peak or 0, memory.used)

    def monitor(self):
        # Poll independently in the background. This wait never paces training.
        while not self.stop.wait(0.1):
            self.sample()

    def __enter__(self):
        try:
            self.nvml = ctypes.CDLL("libnvidia-ml.so.1")
            self.call("nvmlInit_v2")
            self.nvml_initialized = True
            count = ctypes.c_uint()
            self.call("nvmlDeviceGetCount_v2", ctypes.byref(count))
            if count.value != 1:
                raise RuntimeError("GPU telemetry expects exactly one physical NVIDIA GPU")
            self.handle = ctypes.c_void_p()
            self.call("nvmlDeviceGetHandleByIndex_v2", 0, ctypes.byref(self.handle))
        except (OSError, RuntimeError) as exc:
            self.temperature_unavailable(exc)
            self.memory_error = str(exc)
        else:
            self.sample()
            self.thread = threading.Thread(target=self.monitor, name="nvml-monitor", daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *_):
        if self.thread is not None:
            self.stop.set()
            self.thread.join()
        if self.nvml_initialized:
            try:
                self.call("nvmlShutdown")
            except RuntimeError as exc:
                print(f"WARNING: GPU telemetry shutdown: {exc}", file=sys.stderr, flush=True)

    def check(self):
        if self.deadline is not None and time.time() >= self.deadline:
            raise BudgetExpired("Run deadline reached")

    @contextmanager
    def burst(self):
        self.check()
        yield
        # Staging slabs and stage-timing events are reused after the submitted work completes.
        torch.cuda.synchronize()

    def telemetry(self):
        return {
            "temp": self.temperature,
            "max_sampled_temp": self.max_temperature,
            "thermal_warning": self.thermal_warning,
            "nvml_temperature_error": self.temperature_error,
            "nvml_memory_error": self.memory_error,
            "clock_event_reasons_mask": self.clock_reasons,
        }

    def memory(self):
        return {
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
            "peak_device_sampled_mib": None if self.device_peak is None else round(self.device_peak / 2**20, 1),
        }


def atomic_text(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(value)
    temp.replace(path)


def atomic_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, allow_nan=False))


def save_checkpoint(path, state, *, before_publish=None):
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temp)
    if before_publish is not None:
        before_publish()
    temp.replace(path)


@contextmanager
def run_lock(out, resume):
    def check():
        if resume and not (out / "latest.pt").is_file():
            raise FileNotFoundError(out / "latest.pt")
        if not resume and out.exists() and any(p.name != ".lock" for p in out.iterdir()):
            raise FileExistsError(f"{out} is occupied. Use --resume or a fresh run directory.")

    check()
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check()
        yield


def csv_row(path, row, columns=None):
    exists = path.is_file() and path.stat().st_size > 0
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns or row)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def ensure_csv_columns(path, expected):
    """Extend an existing CSV header while preserving the order and values of old cells."""
    if not path.is_file() or not path.stat().st_size:
        return expected
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        columns = tuple(reader.fieldnames or ())
        extended = columns + tuple(name for name in expected if name not in columns)
        if extended == columns:
            return columns
        temp = path.with_suffix(".csv.tmp")
        with temp.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=extended, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(reader)
    temp.replace(path)
    return extended


def recover(out, step):
    for name in ("log.csv", "metrics.csv"):
        path = out / name
        if not path.is_file():
            continue
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            columns = reader.fieldnames
            if not columns:
                continue
            rows = [row for row in reader if row.get("step") and int(row["step"]) <= step]
        temp = path.with_suffix(".csv.tmp")
        with temp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(path)
    samples = out / "samples"
    for path in samples.glob("*"):
        match = re.search(r"([0-9]{7})_(?:ctx|s0\.)", path.name)
        if match and int(match[1]) > step:
            path.unlink()
    index = samples / "media_manifest.json"
    if index.is_file():
        try:
            record = json.loads(index.read_text())
        except (OSError, ValueError):
            return
        index_step = record.get("step") if isinstance(record, dict) else None
        if isinstance(index_step, int) and index_step > step:
            index.unlink()
