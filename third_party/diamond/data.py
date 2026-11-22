"""Minimal Batch shim for the vendored DIAMOND modules (upstream imports `data.Batch`)."""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch


@dataclass
class Batch:
    obs: torch.Tensor
    act: torch.Tensor
    rew: Optional[torch.Tensor] = None
    end: Optional[torch.Tensor] = None
    trunc: Optional[torch.Tensor] = None
    mask_padding: Optional[torch.Tensor] = None
    info: List[Dict[str, Any]] = field(default_factory=list)
    segment_ids: List[Any] = field(default_factory=list)

    def to(self, device):
        out = {}
        for k, v in self.__dict__.items():
            out[k] = v if k in ("info", "segment_ids") or v is None else v.to(device)
        return Batch(**out)
