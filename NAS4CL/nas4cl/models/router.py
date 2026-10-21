"""Input-conditioned noisy top-k router over a site's expert pool.

Gate input is the GAP of the site's input feature map (ResNet analogue of
MoE-Adapters' CLS-token gating).  Ported from MoE-Adapters
``noisy_top_k_gating`` with two deliberate fixes:
- noise is applied only when ``self.training`` is checked *at forward time*
  (the original captured a stale flag at construction, leaking noise into eval);
- the gate can be expanded when experts are added, preserving learned columns.
"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GapNoisyTopKRouter(nn.Module):
    def __init__(self, in_channels: int, num_experts: int, top_k: int) -> None:
        super().__init__()
        assert num_experts >= 1 and 1 <= top_k
        self.in_channels = in_channels
        self.num_experts = num_experts
        self.top_k = min(top_k, num_experts)
        self.w_gate = nn.Parameter(torch.zeros(in_channels, num_experts))
        self.w_noise = nn.Parameter(torch.zeros(in_channels, num_experts))
        # Scale-free preference term. Without it, a zero-init w_gate makes the
        # logits identically 0 and — since zero-init experts also output 0 —
        # the router receives exactly zero gradient forever (MoE cold start).
        self.b_gate = nn.Parameter(torch.zeros(num_experts))

    @torch.no_grad()
    def expand(self, num_new: int, top_k: int, new_bias: float = 0.0) -> None:
        """Append ``num_new`` expert columns, keeping learned ones.

        Args:
            new_bias: logit bias given to the freshly added experts. A positive
                value makes them win the top-k during the step that introduces
                them, so they actually receive gradient (TAS-LoRA's group-wise
                bias init, adapted to incremental steps).  It is set relative to
                the current maximum bias so newer experts always start ahead.
        """
        assert num_new >= 0
        if num_new == 0:
            self.top_k = min(top_k, self.num_experts)
            return
        device = self.w_gate.device
        new_gate = torch.zeros(self.in_channels, self.num_experts + num_new, device=device)
        new_noise = torch.zeros_like(new_gate)
        new_bias_vec = torch.zeros(self.num_experts + num_new, device=device)
        new_gate[:, : self.num_experts] = self.w_gate
        new_noise[:, : self.num_experts] = self.w_noise
        new_bias_vec[: self.num_experts] = self.b_gate
        if new_bias != 0.0:
            new_bias_vec[self.num_experts :] = self.b_gate.max() + new_bias
        self.w_gate = nn.Parameter(new_gate)
        self.w_noise = nn.Parameter(new_noise)
        self.b_gate = nn.Parameter(new_bias_vec)
        self.num_experts += num_new
        self.top_k = min(top_k, self.num_experts)

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        """pooled [B, C_in] -> sparse gate weights [B, num_experts].

        Exactly ``top_k`` entries per row are nonzero and sum to 1.
        """
        assert pooled.dim() == 2 and pooled.size(1) == self.in_channels
        # Routing runs in fp32 regardless of autocast: it is tiny, and mixed
        # fp16 matmul / fp32 softmax otherwise breaks scatter dtype-matching.
        with torch.autocast(device_type=pooled.device.type, enabled=False):
            pooled = pooled.float()
            clean_logits = pooled @ self.w_gate + self.b_gate  # [B, E]
            if self.training:
                noise_std = F.softplus(pooled @ self.w_noise) + 1.0e-2
                logits = clean_logits + torch.randn_like(clean_logits) * noise_std
            else:
                logits = clean_logits
            top_logits, top_indices = logits.topk(self.top_k, dim=1)
            top_gates = F.softmax(top_logits, dim=1)
            gates = torch.zeros_like(logits)
            gates.scatter_(1, top_indices, top_gates)
        assert not torch.isnan(gates).any(), "NaN in router gates"
        return gates
