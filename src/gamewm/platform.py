"""Device selection + synchronization helpers (CUDA / Apple MPS / CPU)."""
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
