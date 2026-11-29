"""CUDA thermal admission and checkpoint bookkeeping for goal v8."""
import csv
import ctypes
import fcntl
import json
import re
import threading
import time
from contextlib import contextmanager

import torch

DUTY = 0.85
THERMAL_LIMIT = 80


class BudgetExpired(RuntimeError):
    pass


class ThermalStop(RuntimeError):
    pass


class Memory(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in ("total", "free", "used")]


class ThermalGuard:
    """Sample NVML during bursts, enforce cooldown between bursts, and fail closed."""
    def __init__(self, deadline):
        self.deadline = deadline
        self.temperature = self.max_temperature = self.device_peak = 0
        self.duty_wait = self.cooldown_wait = 0.0
        self.eligible_at = 0.0
        self.error = None
        self.stop = threading.Event()
        try:
            self.nvml = ctypes.CDLL("libnvidia-ml.so.1")
        except OSError as exc:
            raise RuntimeError("Goal v8 thermal guard requires the NVIDIA NVML library") from exc
        self.call("nvmlInit_v2")
        try:
            count = ctypes.c_uint()
            self.call("nvmlDeviceGetCount_v2", ctypes.byref(count))
            if count.value != 1:
                raise RuntimeError("Goal v8 thermal guard requires exactly one physical NVIDIA GPU")
            self.handle = ctypes.c_void_p()
            self.call("nvmlDeviceGetHandleByIndex_v2", 0, ctypes.byref(self.handle))
        except Exception:
            self.call("nvmlShutdown")
            raise

    def call(self, name, *args):
        status = getattr(self.nvml, name)(*args)
        if status:
            raise RuntimeError(f"NVIDIA thermal guard {name} failed with NVML status {status}")

    def sample(self):
        temperature, memory = ctypes.c_uint(), Memory()
        self.call("nvmlDeviceGetTemperature", self.handle, 0, ctypes.byref(temperature))
        self.call("nvmlDeviceGetMemoryInfo", self.handle, ctypes.byref(memory))
        self.temperature = temperature.value
        self.max_temperature = max(self.max_temperature, self.temperature)
        self.device_peak = max(self.device_peak, memory.used)
        if self.temperature >= THERMAL_LIMIT:
            raise ThermalStop(f"NVIDIA GPU sampled at {self.temperature} °C. GPU work stopped.")

    def monitor(self):
        while not self.stop.wait(0.1):
            try:
                self.sample()
            except RuntimeError as exc:
                self.error = exc
                break

    def __enter__(self):
        try:
            self.sample()
            self.thread = threading.Thread(target=self.monitor, name="nvml-monitor", daemon=True)
            self.thread.start()
        except Exception:
            self.call("nvmlShutdown")
            raise
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.call("nvmlShutdown")

    def check(self):
        if self.error is not None:
            raise self.error
        if self.deadline is not None and time.time() >= self.deadline:
            raise BudgetExpired("Goal v8 deadline reached")

    def wait(self, seconds):
        until = time.monotonic() + seconds
        while (remaining := until - time.monotonic()) > 0:
            self.check()
            time.sleep(min(remaining, 0.1))

    def before(self):
        self.check()
        start = time.monotonic()
        self.wait(max(0, self.eligible_at - start))
        self.duty_wait += time.monotonic() - start
        start = time.monotonic()
        if self.temperature >= 75:
            while self.temperature > 70:
                self.wait(0.25)
        self.cooldown_wait += time.monotonic() - start
        self.check()

    @contextmanager
    def burst(self):
        self.before()
        start = time.monotonic()
        yield
        torch.cuda.synchronize()
        end = time.monotonic()
        self.eligible_at = end + (end - start) * (1 / DUTY - 1)
        try:
            self.sample()
        except RuntimeError as exc:
            self.error = exc

    def memory(self):
        return {
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
            "peak_device_sampled_mib": round(self.device_peak / 2**20, 1),
        }


def atomic_text(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(value)
    temp.replace(path)


def atomic_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, allow_nan=False))


def save_checkpoint(path, state):
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temp)
    temp.replace(path)


@contextmanager
def run_lock(out, resume):
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume and not (out / "latest.pt").is_file():
            raise FileNotFoundError(out / "latest.pt")
        if not resume and any(p.name != ".lock" for p in out.iterdir()):
            raise FileExistsError(f"{out} is occupied. Use --resume or a fresh run directory.")
        yield


def csv_row(path, row):
    exists = path.is_file()
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=row)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def recover(out, step):
    for name in ("log.csv", "metrics.csv"):
        path = out / name
        if not path.is_file():
            continue
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            columns = reader.fieldnames
            rows = [row for row in reader if row.get("step") and int(row["step"]) <= step]
        temp = path.with_suffix(".csv.tmp")
        with temp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(path)
    for path in (out / "samples").glob("*"):
        match = re.search(r"([0-9]{7})_ctx", path.name)
        if match and int(match[1]) > step:
            path.unlink()
