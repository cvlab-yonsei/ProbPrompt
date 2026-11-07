"""Elastic LoCon expert with weight-entangled rank (AutoFormer nesting).

One tensor pair at max_rank; an active rank r uses the prefix slice
(down[:r], up[:, :r]).  Because our LoCon scale is rank-invariant by design
(alpha calibrated at rank 8 -> scale = alpha/8 for every rank), all sliced
subnets share the same output scale — the precondition for entanglement.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from nas4cl.models.locon import LoConExpert


class ElasticLoConExpert(nn.Module):
    def __init__(self, conv: nn.Conv2d, max_rank: int, alpha: float) -> None:
        super().__init__()
        assert conv.groups == 1
        self.max_rank = max_rank
        self.alpha = alpha  # calibrated at rank 8 (scale = alpha / 8, rank-invariant)
        self.conv_meta = (conv.stride, conv.padding, conv.dilation)
        self.down_weight = nn.Parameter(
            torch.empty(max_rank, conv.in_channels, *conv.kernel_size)
        )
        self.up_weight = nn.Parameter(torch.zeros(conv.out_channels, max_rank, 1, 1))
        nn.init.kaiming_uniform_(self.down_weight, a=math.sqrt(5))
        self.pp3_samples = 0
        self.pp3_logsigma0 = 0.0
        self.up_logsigma = None

    def enable_pp3(self, samples: int, init_logsigma: float) -> None:
        """PP3 (ProbPrompt, ECCV'26): the up-projection becomes N(up_weight, diag(exp(up_logsigma))^2).
        Training draws ``samples`` up-projections (reparameterization) and aggregates their deltas with
        query-similarity weights (Eq.9-10); inference uses the mean (up_weight)."""
        self.pp3_samples = samples
        # log std = init + learned offset; weight decay acts on the offset only (pulls back to init, not to 0)
        self.pp3_logsigma0 = init_logsigma
        self.up_logsigma = nn.Parameter(torch.zeros_like(self.up_weight))

    def logsigma(self) -> torch.Tensor:
        return self.pp3_logsigma0 + self.up_logsigma

    @property
    def scale(self) -> float:
        return self.alpha / 8.0

    def forward(self, x: torch.Tensor, active_rank: int, query: torch.Tensor = None) -> torch.Tensor:
        """x [B, C_in, H, W] -> delta [B, C_out, H', W'] using rank prefix.
        query [B, C_out]: GAP of the frozen conv output (PP3 aggregation weights)."""
        assert 1 <= active_rank <= self.max_rank
        stride, padding, dilation = self.conv_meta
        hidden = F.conv2d(
            x, self.down_weight[:active_rank], stride=stride, padding=padding, dilation=dilation
        )  # [B, r, H', W']
        mu = self.up_weight[:, :active_rank]
        if not (self.training and self.pp3_samples > 0):
            return self.scale * F.conv2d(hidden, mu)
        sigma = self.logsigma()[:, :active_rank].exp()
        deltas = torch.stack([F.conv2d(hidden, mu + sigma * torch.randn_like(mu))
                              for _ in range(self.pp3_samples)])  # [Ns, B, C, H, W]
        if query is None:
            return self.scale * deltas.mean(0)
        sim = F.cosine_similarity(deltas.mean((-2, -1)).float(), query.float().unsqueeze(0), dim=-1)  # [Ns, B]
        w = torch.softmax(sim, dim=0).to(deltas.dtype)
        return self.scale * (w[..., None, None, None] * deltas).sum(0)

    @torch.no_grad()
    def materialize(self, conv: nn.Conv2d, active_rank: int, bake_weight: float) -> LoConExpert:
        """Slice to a concrete LoConExpert; ``bake_weight`` (the config-router
        mixture weight) is folded into the up-projection so the committed
        expert needs no router at inference."""
        expert = LoConExpert(conv, active_rank, alpha=self.alpha * active_rank / 8.0)
        expert.down.weight.copy_(self.down_weight[:active_rank])
        expert.up.weight.copy_(self.up_weight[:, :active_rank] * bake_weight)
        return expert
