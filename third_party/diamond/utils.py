"""Minimal utils shim for the vendored DIAMOND modules."""
from typing import Any, Dict, Tuple

import torch

LossAndLogs = Tuple[torch.Tensor, Dict[str, Any]]
