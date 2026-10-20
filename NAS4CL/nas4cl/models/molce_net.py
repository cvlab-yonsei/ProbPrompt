"""MolceNet: frozen ResNet-18 + MoLCE sites + incremental cosine head.

The site list is the static coordinate system that Phase-2's search space
will be encoded over — keep names stable.
"""

from typing import Dict, Iterable, List, Sequence

import torch
import torch.nn as nn

from nas4cl.models.backbone import RESNET18_FEATURE_DIM, backbone_bn_modules
from nas4cl.models.cosine_head import IncrementalCosineHead
from nas4cl.models.moe_locon import MoLCEConv2d

# All candidate LoCon sites in ResNet-18 (BasicBlock convs + stage downsamples).
_ALL_SITES: List[str] = [
    f"layer{stage}.{block}.{conv}"
    for stage in (1, 2, 3, 4)
    for block in (0, 1)
    for conv in ("conv1", "conv2")
] + [f"layer{stage}.0.downsample.0" for stage in (2, 3, 4)]

SITE_PRESETS: Dict[str, List[str]] = {
    "all": _ALL_SITES,
    "layer34": [s for s in _ALL_SITES if s.startswith(("layer3", "layer4"))],
    "layer4": [s for s in _ALL_SITES if s.startswith("layer4")],
}


def resolve_sites(preset: str) -> List[str]:
    assert preset in SITE_PRESETS, f"unknown site preset '{preset}' (have {list(SITE_PRESETS)})"
    return list(SITE_PRESETS[preset])


class MolceNet(nn.Module):
    """backbone (feature extractor) + optional MoLCE sites + cosine head."""

    def __init__(
        self,
        backbone: nn.Module,
        head: IncrementalCosineHead,
        sites: Dict[str, MoLCEConv2d],
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.sites = sites  # references into backbone modules (not re-registered)

    def features(
        self,
        x: torch.Tensor,
        bypass: bool = False,
        allowed_steps: torch.Tensor = None,
        soft_step_weights: torch.Tensor = None,
    ) -> torch.Tensor:
        """x [B, 3, 224, 224] -> GAP features [B, 512].

        Args:
            bypass: skip every expert (pure frozen path) — the reference space
                for feature statistics and the step discriminator.
            allowed_steps: [B] step ids; per sample, only experts introduced at
                that step are routed to (hard isolation).
            soft_step_weights: [B, T] step posterior; each expert's gate is
                scaled by its step's mass (soft isolation).  Mutually exclusive
                with ``allowed_steps``.
        """
        assert allowed_steps is None or soft_step_weights is None
        for site in self.sites.values():
            site.bypass = bypass
            site.step_filter = allowed_steps
            site.soft_step_weights = soft_step_weights
        try:
            features = self.backbone(x)  # [B, 512]
        finally:
            for site in self.sites.values():
                site.bypass = False
                site.step_filter = None
                site.soft_step_weights = None
        assert features.dim() == 2 and features.size(1) == RESNET18_FEATURE_DIM
        return features

    def forward(
        self,
        x: torch.Tensor,
        bypass: bool = False,
        allowed_steps: torch.Tensor = None,
        soft_step_weights: torch.Tensor = None,
    ) -> torch.Tensor:
        """x [B, 3, 224, 224] -> masked logits [B, num_classes]."""
        return self.head(
            self.features(
                x,
                bypass=bypass,
                allowed_steps=allowed_steps,
                soft_step_weights=soft_step_weights,
            )
        )

    # ---- incremental-step operations -------------------------------------

    def add_step_experts(self, num: int, rank: int, step: int) -> None:
        for site in self.sites.values():
            site.add_experts(num, rank, step)

    def freeze_step_experts(self, num_to_freeze: int) -> Dict[str, List[int]]:
        return {name: site.freeze_most_used(num_to_freeze) for name, site in self.sites.items()}

    def freeze_experts_of_step(self, step: int) -> None:
        """Freeze every expert introduced at ``step`` (isolation mode: a
        step's experts are final once that step ends)."""
        for site in self.sites.values():
            ids = [i for i in range(site.num_experts) if int(site.expert_step[i]) == step]
            site.freeze_experts(ids)

    # ---- v2 elastic-bank operations (site order = resolve_sites order) ----

    def site_list(self) -> List:
        return list(self.sites.values())

    def attach_elastic_banks(self, bank_size: int, max_rank: int, step: int) -> None:
        for site in self.sites.values():
            site.attach_elastic_bank(bank_size, max_rank, step)

    def detach_elastic_banks(self) -> None:
        for site in self.sites.values():
            site.detach_elastic_bank()

    def set_elastic_config(
        self,
        num_experts: int,
        rank: int,
        site_mask: Sequence[bool],
        weights: torch.Tensor,
    ) -> None:
        """Apply a sampled subconfig: ``weights`` [num_sites, bank] comes from
        the ConfigRouter; ``site_mask`` switches whole sites on/off."""
        sites = self.site_list()
        assert len(site_mask) == len(sites) and weights.size(0) == len(sites)
        for i, site in enumerate(sites):
            site.elastic_cfg = (num_experts, rank, weights[i], bool(site_mask[i]))

    def elastic_parameters(self) -> List[torch.nn.Parameter]:
        params: List[torch.nn.Parameter] = []
        for site in self.sites.values():
            if site.elastic_bank is not None:
                params += list(site.elastic_bank.parameters())
        return params

    def materialize_winner(
        self,
        num_experts: int,
        rank: int,
        site_mask: Sequence[bool],
        weights: torch.Tensor,
        step: int,
    ) -> None:
        """Commit the search winner: masked-on sites bake their mixture into
        frozen static experts; masked-off sites just drop their bank."""
        sites = self.site_list()
        for i, site in enumerate(sites):
            if num_experts > 0 and bool(site_mask[i]):
                site.materialize_elastic(num_experts, rank, weights[i], step)
            else:
                site.detach_elastic_bank()

    # ---- parameter bookkeeping -------------------------------------------

    def param_groups(self, lrs: Dict[str, float]) -> List[Dict]:
        """Optimizer param groups keyed by role: expert / router / bn / head.

        Only requires_grad parameters are included; call AFTER model adaptation
        for the step (adapt model -> then rebuild optimizer).
        """
        expert_params, router_params = [], []
        for site in self.sites.values():
            expert_params += [p for e in site.experts for p in e.parameters() if p.requires_grad]
            router_params += [p for p in site.router.parameters() if p.requires_grad]
        bn_params = [
            p
            for bn in backbone_bn_modules(self.backbone)
            for p in (bn.weight, bn.bias)
            if p is not None and p.requires_grad
        ]
        head_params = [p for p in self.head.parameters() if p.requires_grad]
        # Controlled backbone adaptation (Track A): any remaining trainable
        # backbone params (e.g. layer4 convs) not already claimed above.
        claimed = {id(p) for p in expert_params + router_params + bn_params}
        bb_params = [
            p
            for p in self.backbone.parameters()
            if p.requires_grad and id(p) not in claimed
        ]
        groups = [
            {"params": expert_params, "lr": lrs["expert"], "name": "expert"},
            {"params": router_params, "lr": lrs["router"], "name": "router"},
            {"params": bn_params, "lr": lrs["bn"], "name": "bn"},
            {"params": head_params, "lr": lrs["head"], "name": "head"},
            {"params": bb_params, "lr": lrs.get("bb", 0.0), "name": "bb"},
        ]
        return [g for g in groups if g["params"]]

    def extra_parameter_count(self) -> int:
        """Total added (expert+router) parameters across sites — search budget."""
        return sum(site.extra_parameter_count() for site in self.sites.values())

    def molce_state(self) -> Dict:
        """Per-site pool summary for logging/analysis."""
        return {
            name: {
                "num_experts": site.num_experts,
                "frozen": site.expert_frozen.tolist(),
                "expert_step": site.expert_step.tolist(),
            }
            for name, site in self.sites.items()
        }

    def pool_structure(self) -> Dict[str, List[Dict]]:
        """Full pool description (rank/step/frozen per expert) — enough to
        rebuild an identically-shaped model before a state_dict load."""
        return {
            name: [
                {
                    "rank": site.experts[i].rank,
                    "step": int(site.expert_step[i]),
                    "frozen": bool(site.expert_frozen[i]),
                    "static": bool(site.expert_static[i]),
                }
                for i in range(site.num_experts)
            ]
            for name, site in self.sites.items()
        }

    def restore_pool_structure(self, structure: Dict[str, List[Dict]]) -> None:
        """Recreate expert pools (shapes only) from :meth:`pool_structure`.

        Call on a freshly built model BEFORE loading the matching state_dict;
        weights/bias values are then overwritten by the load.
        """
        for name, experts in structure.items():
            site = self.sites[name]
            assert site.num_experts == 0, f"site {name} already has experts"
            for e in experts:
                if e.get("static", False):
                    # static experts never touched the GAP router — restoring
                    # via add_experts would expand it and break state loading
                    site.append_expert_shell(e["rank"], e["step"], e["frozen"], True)
                else:
                    site.add_experts(1, e["rank"], e["step"])
                    if e["frozen"]:
                        site.freeze_experts([site.num_experts - 1])
