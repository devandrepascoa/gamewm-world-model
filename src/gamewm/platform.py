"""Device selection + synchronization helpers (CUDA / Apple MPS only)."""
import os
import torch


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(dev):
    """Synchronize the accelerator before/after timing measurements."""
    t = dev.type if hasattr(dev, "type") else str(dev)
    if t == "cuda":
        torch.cuda.synchronize()
    elif t == "mps":
        torch.mps.synchronize()


def describe(dev):
    t = dev.type if hasattr(dev, "type") else str(dev)
    if t == "cuda":
        return f"cuda:{torch.cuda.get_device_name(0)}"
    if t == "mps":
        return "mps (apple silicon)"
    return "cpu"


def require_accelerator(component="run"):
    """Return CUDA/MPS device; raise on CPU unless explicitly overridden for tests."""
    dev = get_device()
    if dev.type == "cpu" and os.environ.get("GAMEWM_ALLOW_CPU", "0") != "1":
        raise RuntimeError(
            f"[{component}] GPU required (CUDA or Apple MPS) but none is available. "
            "CPU is disabled by policy; set GAMEWM_ALLOW_CPU=1 only for unit tests.")
    return dev
