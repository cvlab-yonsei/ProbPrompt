"""Cosine classifier with class-incremental activation masking.

- :class:`CosineLinear`: LUCIR-style cosine similarity head (no bias, single
  learnable scale) — ported from avalanche ``models/cosine_layer.py`` (the
  buggy ``CosineIncrementalClassifier`` there is intentionally NOT ported).
- :class:`IncrementalCosineHead`: allocates all ``num_classes`` outputs up
  front (total class count is known in our protocol) and masks logits of
  classes not yet marked active.  Activation is an explicit API call, not an
  implicit training-mode side effect.
- :func:`masked_cross_entropy`: CE restricted to a class subset (replay-free
  standard), ported from avalanche ``training/losses.py`` with sorted classes.
"""

import math
from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

_MASK_VALUE = -1.0e4


class CosineLinear(nn.Module):
    """out = sigma * normalize(x) @ normalize(W)^T.

    Shapes: x [B, in_features] -> logits [B, out_features].
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.sigma = nn.Parameter(torch.ones(1))
        stdv = 1.0 / math.sqrt(in_features)
        nn.init.uniform_(self.weight, -stdv, stdv)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dim() == 2 and x.size(1) == self.in_features, f"bad input shape {tuple(x.shape)}"
        cosine = F.linear(F.normalize(x, p=2, dim=1), F.normalize(self.weight, p=2, dim=1))
        return self.sigma * cosine


class IncrementalCosineHead(nn.Module):
    """Fixed-size cosine head with an explicit active-class mask.

    ``active_units`` is a registered int8 buffer so it survives state_dict
    round-trips (avalanche IncrementalClassifier pattern).  Logits of inactive
    classes are filled with -1e4 in every mode (train and eval).
    """

    def __init__(self, in_features: int, num_classes: int) -> None:
        super().__init__()
        self.classifier = CosineLinear(in_features, num_classes)
        self.register_buffer("active_units", torch.zeros(num_classes, dtype=torch.int8))
        # Classes whose prototype rows are gradient-frozen: they still act as
        # negatives in a seen-masked CE (calibrating new vs old) but never
        # receive gradient — replay-free protection of old prototypes.
        # Non-persistent: re-set every step by the CIL loop, so checkpoints
        # (including pre-existing base checkpoints) stay compatible.
        self.register_buffer(
            "frozen_units", torch.zeros(num_classes, dtype=torch.int8), persistent=False
        )

    @property
    def num_classes(self) -> int:
        return self.classifier.out_features

    def mark_active(self, classes: Sequence[int]) -> None:
        for c in classes:
            assert 0 <= c < self.num_classes, f"class {c} out of range"
        self.active_units[list(classes)] = 1

    def active_classes(self) -> List[int]:
        return torch.nonzero(self.active_units, as_tuple=False).flatten().tolist()

    def set_frozen_classes(self, classes: Sequence[int]) -> None:
        """Freeze prototype rows of ``classes`` (replaces the previous set)."""
        self.frozen_units.zero_()
        for c in classes:
            assert 0 <= c < self.num_classes, f"class {c} out of range"
        self.frozen_units[list(classes)] = 1

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        weight = self.classifier.weight  # [num_classes, in_features]
        if bool(self.frozen_units.any()):
            frozen = self.frozen_units.to(torch.bool).unsqueeze(1)  # [num_classes, 1]
            weight = torch.where(frozen, weight.detach(), weight)
        cosine = F.linear(
            F.normalize(features, p=2, dim=1), F.normalize(weight, p=2, dim=1)
        )
        logits = self.classifier.sigma * cosine  # [B, num_classes]
        mask = self.active_units.to(torch.bool).logical_not()
        return logits.masked_fill(mask.unsqueeze(0), _MASK_VALUE)


def masked_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    classes: Sequence[int],
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Cross-entropy over a class subset.

    Slices logits to ``sorted(classes)`` columns and remaps targets to subset
    positions; classes outside the subset receive no gradient.

    Args:
        logits: [B, num_classes] full logits.
        targets: [B] global labels — every target must belong to ``classes``.
        classes: class subset defining the CE support.
    """
    subset = sorted(set(int(c) for c in classes))
    index = torch.as_tensor(subset, device=logits.device, dtype=torch.long)
    position = torch.full((logits.size(1),), -1, device=logits.device, dtype=torch.long)
    position[index] = torch.arange(len(subset), device=logits.device)
    local_targets = position[targets]
    assert (local_targets >= 0).all(), "target outside the masked class subset"
    return F.cross_entropy(logits[:, index], local_targets, label_smoothing=label_smoothing)
