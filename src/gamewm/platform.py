"""Device selection + synchronization helpers (CUDA only).

This project runs on the RTX 3060 training host; CPU is allowed only for tests via
``GAMEWM_ALLOW_CPU=1``.
"""
import os

import torch


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def sync(device=None):
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def describe():
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        return f"cuda ({name}, {mem:.1f} GB)"
    return "cpu"


def require_accelerator(component):
    """Return a CUDA device; raise on CPU unless explicitly overridden for tests."""
    dev = get_device()
    if dev.type == "cuda":
        return dev
    if os.environ.get("GAMEWM_ALLOW_CPU") == "1":
        return dev
    raise RuntimeError(
        f"[{component}] GPU required (CUDA) but none is available. "
        "Set GAMEWM_ALLOW_CPU=1 only for CPU tests."
    )
