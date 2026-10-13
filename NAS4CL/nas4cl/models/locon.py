"""LoCon expert: a low-rank residual delta for an existing Conv2d.

Structure (see proposal/LoRA_for_CNN.md)::

    down: Conv2d(C_in, rank, k, stride, padding, dilation, bias=False)  # kaiming
    up:   Conv2d(rank, C_out, 1, bias=False)                            # zero-init

    expert(x) = (alpha / rank) * up(down(x))            # exact no-op at init

Because ``up`` is 1x1, the delta merges exactly into the original kernel:
``dW[o,i,ky,kx] = (alpha/rank) * sum_r up[o,r] * down[r,i,ky,kx]``.
"""

import math

import torch
import torch.nn as nn


class LoConExpert(nn.Module):
    def __init__(self, conv: nn.Conv2d, rank: int, alpha: float) -> None:
        super().__init__()
        assert conv.groups == 1, "LoCon does not support grouped/depthwise conv"
        assert rank >= 1
        self.rank = rank
        self.alpha = alpha
        self.down = nn.Conv2d(
            conv.in_channels,
            rank,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            bias=False,
        )
        self.up = nn.Conv2d(rank, conv.out_channels, kernel_size=1, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    @property
    def scale(self) -> float:
        return self.alpha / self.rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, C_in, H, W] -> delta [B, C_out, H', W'] (matches conv output)."""
        return self.scale * self.up(self.down(x))

    @torch.no_grad()
    def merge_delta(self) -> torch.Tensor:
        """Equivalent kernel delta dW [C_out, C_in, kH, kW] for exact merging."""
        # up.weight: [C_out, rank, 1, 1] -> [C_out, rank]; down.weight: [rank, C_in, kH, kW]
        up = self.up.weight.squeeze(-1).squeeze(-1)
        delta = torch.einsum("or,rikl->oikl", up, self.down.weight)
        return self.scale * delta

    def num_parameters(self) -> int:
        return self.down.weight.numel() + self.up.weight.numel()
