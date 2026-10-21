"""Mixture-of-LoCon-Experts wrapper around a frozen Conv2d, plus site replacement.

Design points:
- **Output blending**: y = conv(x) + sum_i w_i * expert_i(x).  This is the
  mathematically standard mixture (TAS-LoRA blends the low-rank *factors*,
  which is not equal to the mixture of deltas and forces equal ranks) and it
  allows experts of different ranks in one pool — a prerequisite for the
  Phase-2 elastic-rank search space.
- Experts are zero-init (up-proj = 0), so adding experts mid-stream is an
  exact no-op until they are trained.
- ``usage_count`` tracks how often each expert is selected during training;
  the CIL loop freezes the most-used experts at step end (MoE-Adapters mtil
  ``choose_map`` mechanism, exposed as an explicit API).
"""

from typing import Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from nas4cl.models.locon import LoConExpert
from nas4cl.models.router import GapNoisyTopKRouter


class MoLCEConv2d(nn.Module):
    """conv (frozen) + expert pool + per-site router."""

    def __init__(self, conv: nn.Conv2d, top_k: int, alpha: float, new_expert_bias: float = 0.0) -> None:
        super().__init__()
        self.conv = conv
        self.conv.weight.requires_grad = False
        if self.conv.bias is not None:
            self.conv.bias.requires_grad = False
        self.top_k = top_k
        self.alpha = alpha
        self.new_expert_bias = new_expert_bias
        # Runtime routing controls (plain attrs, set by MolceNet per forward):
        # bypass=True skips all experts (pure frozen path — the reference
        # feature space for statistics and the step discriminator);
        # step_filter is a [B] tensor of allowed step ids per sample, or None;
        # soft_step_weights is a [B, T] step posterior — each expert's gate is
        # scaled by its introduction step's mass (soft isolation).
        self.bypass: bool = False
        self.step_filter = None
        self.soft_step_weights = None
        self.experts = nn.ModuleList()
        self.router: GapNoisyTopKRouter = GapNoisyTopKRouter(conv.in_channels, 1, 1)
        self.register_buffer("usage_count", torch.zeros(0, dtype=torch.long))
        self.register_buffer("expert_step", torch.zeros(0, dtype=torch.long))  # step each expert was added
        self.register_buffer("expert_frozen", torch.zeros(0, dtype=torch.bool))
        # Static experts (v2): mixture weight already baked into their scale —
        # they bypass the GAP router and contribute step_mass * expert(x).
        self.register_buffer("expert_static", torch.zeros(0, dtype=torch.bool))
        # Elastic bank (v2 supernet phase): current step's shared-weight bank.
        self.elastic_bank: nn.ModuleList = None  # set via attach_elastic_bank
        self.elastic_step: int = -1
        self.elastic_cfg = None  # (num_experts, rank, weights [bank], site_on)

    @property
    def num_experts(self) -> int:
        return len(self.experts)

    def add_experts(self, num: int, rank: int, step: int) -> None:
        """Append ``num`` zero-init experts of ``rank`` (safe mid-stream)."""
        assert num >= 0
        device = self.conv.weight.device
        # ``alpha`` is calibrated at rank 8; scaling it with rank keeps the
        # LoCon output scale (alpha/rank) constant across ranks — otherwise
        # low-rank experts get an 8/rank-times larger delta and diverge at
        # higher learning rates (observed as NaN with rank 2, lr 5e-2).
        effective_alpha = self.alpha * rank / 8.0
        for _ in range(num):
            self.experts.append(LoConExpert(self.conv, rank, effective_alpha).to(device))
        for name in ("usage_count", "expert_step", "expert_frozen", "expert_static"):
            old = getattr(self, name)
            pad_value = step if name == "expert_step" else 0
            pad = torch.full((num,), pad_value, dtype=old.dtype, device=old.device)
            setattr(self, name, torch.cat([old, pad]))
        if self.num_experts > 0:
            if self.router.in_channels != self.conv.in_channels or self.router.num_experts > self.num_experts:
                raise AssertionError("router/pool inconsistency")
            self.router.expand(
                self.num_experts - self.router.num_experts,
                self.top_k,
                new_bias=self.new_expert_bias if step > 0 else 0.0,
            )

    def append_expert_shell(self, rank: int, step: int, frozen: bool, static: bool) -> None:
        """Append one expert of the right SHAPE without touching the GAP
        router (static experts never use it) — for snapshot restoration;
        weights are overwritten by the subsequent state_dict load."""
        device = self.conv.weight.device
        effective_alpha = self.alpha * rank / 8.0
        self.experts.append(LoConExpert(self.conv, rank, effective_alpha).to(device))
        for name, value in (
            ("usage_count", 0),
            ("expert_step", step),
            ("expert_frozen", int(frozen)),
            ("expert_static", int(static)),
        ):
            old = getattr(self, name)
            setattr(
                self,
                name,
                torch.cat([old, torch.full((1,), value, dtype=old.dtype, device=old.device)]),
            )
        if frozen:
            for p in self.experts[-1].parameters():
                p.requires_grad = False

    def freeze_experts(self, expert_ids: Sequence[int]) -> None:
        for i in expert_ids:
            for p in self.experts[i].parameters():
                p.requires_grad = False
            self.expert_frozen[i] = True

    def freeze_most_used(self, num_to_freeze: int) -> List[int]:
        """Freeze the top-``num_to_freeze`` most-used *unfrozen* experts; reset usage."""
        trainable = [i for i in range(self.num_experts) if not bool(self.expert_frozen[i])]
        ranked = sorted(trainable, key=lambda i: int(self.usage_count[i]), reverse=True)
        chosen = ranked[:num_to_freeze]
        self.freeze_experts(chosen)
        self.usage_count.zero_()
        return chosen

    # ---- v2: elastic bank + static experts ---------------------------------

    def attach_elastic_bank(self, bank_size: int, max_rank: int, step: int) -> None:
        from nas4cl.models.elastic_locon import ElasticLoConExpert

        device = self.conv.weight.device
        self.elastic_bank = nn.ModuleList(
            ElasticLoConExpert(self.conv, max_rank, self.alpha).to(device)
            for _ in range(bank_size)
        )
        self.elastic_step = step
        self.elastic_cfg = None

    def detach_elastic_bank(self) -> None:
        self.elastic_bank = None
        self.elastic_cfg = None
        self.elastic_step = -1

    def materialize_elastic(
        self, num_experts: int, rank: int, weights: torch.Tensor, step: int
    ) -> None:
        """Commit the winner: slice the bank to (e, r), bake mixture weights
        into the up-projections, append as frozen STATIC experts."""
        assert self.elastic_bank is not None
        device = self.conv.weight.device
        start = self.num_experts
        for i in range(num_experts):
            expert = self.elastic_bank[i].materialize(self.conv, rank, float(weights[i]))
            self.experts.append(expert.to(device))
        pad = num_experts
        for name, value in (
            ("usage_count", 0),
            ("expert_step", step),
            ("expert_frozen", 1),
            ("expert_static", 1),
        ):
            old = getattr(self, name)
            setattr(
                self,
                name,
                torch.cat([old, torch.full((pad,), value, dtype=old.dtype, device=old.device)]),
            )
        self.freeze_experts(range(start, self.num_experts))
        self.detach_elastic_bank()

    def _step_mass(self, step_id: int, batch: int, device: torch.device) -> torch.Tensor:
        """Per-sample multiplier for experts of ``step_id`` under the current
        routing controls: hard filter -> {0,1}; soft weights -> posterior mass;
        neither -> 1."""
        if self.step_filter is not None:
            return (self.step_filter.to(device) == step_id).float()
        if self.soft_step_weights is not None:
            return self.soft_step_weights.to(device)[:, step_id]
        return torch.ones(batch, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, C_in, H, W] -> y [B, C_out, H', W']."""
        y = self.conv(x)
        if self.bypass:
            return y
        batch = x.size(0)

        # v2 static experts: baked mixture weights, no GAP router involved.
        if self.num_experts > 0 and bool(self.expert_static.any()):
            assert bool(self.expert_static.all()), "mixing static and routed experts is unsupported"
            for i, expert in enumerate(self.experts):
                mass = self._step_mass(int(self.expert_step[i]), batch, x.device)  # [B]
                if torch.any(mass > 0):
                    y = y + mass.view(-1, 1, 1, 1) * expert(x)
            return y + self._elastic_delta(x, y)

        if self.num_experts == 0:
            return y + self._elastic_delta(x, y)
        pooled = F.adaptive_avg_pool2d(x, 1).flatten(1)  # [B, C_in]
        gates = self.router(pooled)  # [B, E] sparse
        if self.step_filter is not None:
            # Keep only experts whose introduction step is allowed per sample,
            # then renormalize.  Samples with no allowed expert pass through.
            allowed = self.expert_step.unsqueeze(0) == self.step_filter.to(x.device).unsqueeze(1)
            gates = gates * allowed  # [B, E]
            gates = gates / gates.sum(dim=1, keepdim=True).clamp_min(1.0e-8)
        elif self.soft_step_weights is not None:
            # Scale each expert by its step's posterior mass — deliberately NOT
            # renormalized: low routing confidence shrinks every expert delta,
            # degrading gracefully toward the frozen path.
            weights = self.soft_step_weights.to(x.device)  # [B, T]
            gates = gates * weights[:, self.expert_step]  # [B, E]
        if self.training:
            self.usage_count += (gates > 0).sum(dim=0).to(self.usage_count.dtype)
        for i, expert in enumerate(self.experts):
            weight = gates[:, i]
            if not torch.any(weight > 0):
                continue
            y = y + weight.view(-1, 1, 1, 1) * expert(x)
        return y + self._elastic_delta(x, y)

    def _elastic_delta(self, x: torch.Tensor, y: torch.Tensor = None) -> torch.Tensor:
        """Contribution of the current step's elastic bank (v2 supernet phase).

        delta = step_mass(elastic_step) * sum_{i<e} weights[i] * bank_i(x, r);
        zero when no bank is attached, no config is set, or the site is off.
        """
        if self.elastic_bank is None or self.elastic_cfg is None:
            return torch.zeros(1, device=x.device, dtype=x.dtype)  # broadcast no-op
        num_experts, rank, weights, site_on = self.elastic_cfg
        if not site_on or num_experts == 0:
            return torch.zeros(1, device=x.device, dtype=x.dtype)
        delta = None
        query = y.mean((2, 3)) if y is not None else None
        for i in range(num_experts):
            term = weights[i] * self.elastic_bank[i](x, rank, query)
            delta = term if delta is None else delta + term
        mass = self._step_mass(self.elastic_step, x.size(0), x.device)  # [B]
        return mass.view(-1, 1, 1, 1) * delta

    def extra_parameter_count(self) -> int:
        """Expert + router parameters (counted toward the search budget)."""
        expert_params = sum(e.num_parameters() for e in self.experts)
        router_params = sum(p.numel() for p in self.router.parameters())
        return expert_params + router_params


def _get_parent(root: nn.Module, dotted_name: str) -> nn.Module:
    parent = root
    for part in dotted_name.split(".")[:-1]:
        parent = getattr(parent, part)
    return parent


def replace_with_molce(
    backbone: nn.Module,
    site_names: Sequence[str],
    top_k: int,
    alpha: float,
    new_expert_bias: float = 0.0,
) -> Dict[str, MoLCEConv2d]:
    """Swap each named Conv2d for a MoLCEConv2d wrapping it, in place.

    Must be called AFTER loading pretrained weights and BEFORE any DDP wrap
    (TAS-LoRA wrapped DDP first and lost gradient sync — do not repeat).
    """
    sites: Dict[str, MoLCEConv2d] = {}
    for name in site_names:
        conv = backbone.get_submodule(name)
        assert isinstance(conv, nn.Conv2d), f"site {name} is {type(conv).__name__}, not Conv2d"
        wrapper = MoLCEConv2d(conv, top_k=top_k, alpha=alpha, new_expert_bias=new_expert_bias)
        parent = _get_parent(backbone, name)
        setattr(parent, name.split(".")[-1], wrapper)
        sites[name] = wrapper
    return sites
