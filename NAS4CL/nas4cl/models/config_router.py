"""Config-conditioned router — the TAS-LoRA mechanism ported to CIL steps.

TAS-LoRA routes a Mixture-of-LoRA-Experts on the *architecture descriptor* of
the sampled subnet (input-image-independent, hence mergeable).  Our v2 analog:
the descriptor is the step's subconfig (num_experts e, rank r, site mask), and
the output is a per-site mixture over the elastic bank's active experts.
A single step has one config at a time, so an MLP over embeddings suffices
(no LSTM over blocks as in the ViT original).

Warmup protocol (also from TAS-LoRA): while ``warmup`` is True the router
returns a uniform mixture over the active experts so the bank specializes
before routing starts to differentiate.
"""

from typing import Sequence

import torch
import torch.nn as nn

RANK_CHOICES = (2, 4, 8)


class ConfigRouter(nn.Module):
    def __init__(
        self,
        num_sites: int,
        bank_size: int = 4,
        max_experts: int = 4,
        embed_dim: int = 8,
        hidden_dim: int = 64,
        group_bias: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_sites = num_sites
        self.bank_size = bank_size
        self.embed_experts = nn.Embedding(max_experts + 1, embed_dim)  # e in 0..max
        self.embed_rank = nn.Embedding(len(RANK_CHOICES), embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(2 * embed_dim + num_sites, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_sites * bank_size),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)  # start at uniform mixture
        self.warmup = True
        # TL2 (TAS-LoRA group router initialization): configs of rank group g start with bias beta on
        # bank expert g, so experts specialize per group instead of collapsing to one shared solution.
        if group_bias > 0:
            table = torch.zeros(len(RANK_CHOICES), bank_size)
            for g in range(len(RANK_CHOICES)):
                table[g, g % bank_size] = group_bias
            self.group_table = nn.Parameter(table)
        else:
            self.group_table = None

    def forward(self, num_experts: int, rank: int, site_mask: torch.Tensor) -> torch.Tensor:
        """(e, r, mask [num_sites]) -> mixture weights [num_sites, bank_size].

        Rows of inactive sites are still returned (caller applies the mask);
        experts beyond ``num_experts`` get exactly zero weight.
        """
        assert 0 <= num_experts <= self.bank_size
        device = site_mask.device
        if num_experts == 0:
            return torch.zeros(self.num_sites, self.bank_size, device=device)

        active = torch.zeros(self.bank_size, device=device)
        active[:num_experts] = 1.0
        if self.warmup:
            weights = active / num_experts
            return weights.unsqueeze(0).expand(self.num_sites, -1).clone()

        rank_index = torch.tensor(RANK_CHOICES.index(rank), device=device)
        descriptor = torch.cat(
            [
                self.embed_experts(torch.tensor(num_experts, device=device)),
                self.embed_rank(rank_index),
                site_mask.float(),
            ]
        )  # [2*embed + num_sites]
        logits = self.mlp(descriptor).view(self.num_sites, self.bank_size)
        if self.group_table is not None:
            logits = logits + self.group_table[rank_index].unsqueeze(0)
        logits = logits.masked_fill((active == 0).unsqueeze(0), float("-inf"))
        return torch.softmax(logits, dim=1)
