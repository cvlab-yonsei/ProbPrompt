"""Small shared utilities: meters, parameter accounting, checkpoints."""

from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import torch
import torch.nn as nn


class AverageMeter:
    """Tracks a running (weighted) average of a scalar metric."""

    def __init__(self) -> None:
        self.sum = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.sum += float(value) * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / max(self.count, 1)


def count_parameters(module: nn.Module, trainable_only: bool = False) -> int:
    """Number of parameters in ``module`` (optionally only trainable ones)."""
    return sum(
        p.numel()
        for p in module.parameters()
        if (p.requires_grad or not trainable_only)
    )


def save_checkpoint(path: Path, state: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path: Path, map_location: str = "cpu") -> Dict[str, Any]:
    assert Path(path).is_file(), f"checkpoint not found: {path}"
    return torch.load(path, map_location=map_location)


def module_device(module: nn.Module) -> torch.device:
    return next(module.parameters()).device


def freeze_(parameters: Iterable[nn.Parameter]) -> None:
    for p in parameters:
        p.requires_grad = False


def get_device(index: Optional[int] = None) -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda" if index is None else f"cuda:{index}")
    return torch.device("cpu")
