"""Save/load a full search-state snapshot (model + expert pools + feature store).

Candidate evaluations run in separate processes: each loads the snapshot,
trains its candidate config, reports fitness and exits — the orchestrator's
committed model is never touched, so no in-process rollback is needed.
"""

from pathlib import Path
from typing import Optional, Tuple

import torch

from nas4cl.config import Config
from nas4cl.models.backbone import build_resnet18, freeze_backbone
from nas4cl.models.cosine_head import IncrementalCosineHead
from nas4cl.models.feature_stats import ClassFeatureStore
from nas4cl.models.molce_net import MolceNet, resolve_sites
from nas4cl.models.moe_locon import replace_with_molce


def save_snapshot(path: Path, model: MolceNet, store: ClassFeatureStore, expert_keys=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    any_site = next(iter(model.sites.values()), None)
    torch.save(
        {
            "model": model.state_dict(),
            "pool": model.pool_structure(),
            "store": store.state_dict(),
            "expert_keys": expert_keys.state_dict() if expert_keys is not None else None,
            # Construction hyperparameters, verified on load so a cfg drift
            # between saver and loader fails loudly instead of silently.
            "molce_hparams": {
                "site_names": sorted(model.sites.keys()),
                "top_k": any_site.top_k if any_site else None,
                "alpha": any_site.alpha if any_site else None,
                "new_expert_bias": any_site.new_expert_bias if any_site else None,
            },
        },
        path,
    )


def load_snapshot(
    cfg: Config, path: Path, device: torch.device
) -> Tuple[MolceNet, ClassFeatureStore]:
    """Rebuild the molce model + feature store exactly as saved."""
    payload = torch.load(path, map_location="cpu")
    saved = payload["molce_hparams"]
    assert saved["site_names"] == sorted(resolve_sites(cfg.molce.sites)), "site preset drift"
    if saved["top_k"] is not None:
        assert saved["top_k"] == cfg.molce.top_k, "top_k drift between save and load"
        assert saved["alpha"] == cfg.molce.alpha, "alpha drift between save and load"
        assert saved["new_expert_bias"] == cfg.molce.new_expert_bias, "bias drift"
    backbone = build_resnet18(cifar_stem=cfg.model.cifar_stem)
    head = IncrementalCosineHead(512, cfg.cil.num_classes)
    sites = replace_with_molce(
        backbone,
        resolve_sites(cfg.molce.sites),
        top_k=cfg.molce.top_k,
        alpha=cfg.molce.alpha,
        new_expert_bias=cfg.molce.new_expert_bias,
    )
    model = MolceNet(backbone, head, sites)
    model.restore_pool_structure(payload["pool"])
    model.load_state_dict(payload["model"], strict=True)
    freeze_backbone(backbone, bn_affine_trainable=cfg.model.bn_affine_trainable)
    # Re-apply expert freezing (requires_grad is not part of the state_dict).
    for name, experts in payload["pool"].items():
        model.sites[name].freeze_experts([i for i, e in enumerate(experts) if e["frozen"]])
    model = model.to(device)

    from nas4cl.models.feature_stats import make_store

    store = make_store(cfg, device)
    store.load_state_dict(payload["store"])
    return model, store


def load_expert_keys(cfg: Config, path: Path):
    """ExpertKeyStore saved alongside a snapshot (None when the run does not use stick routing)."""
    payload = torch.load(path, map_location="cpu")
    if payload.get("expert_keys") is None:
        return None
    from nas4cl.models.step_discriminator import ExpertKeyStore

    keys = ExpertKeyStore(cfg.cil.num_classes, 512, cfg.cil.cov_shrinkage, cfg.cil.replay_transform,
                          cfg.cil.tukey_lambda)
    keys.load_state_dict(payload["expert_keys"])
    return keys
