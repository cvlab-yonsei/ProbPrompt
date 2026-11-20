"""Inherited evaluation (v2): apply a supernet snapshot + subconfig, no training."""

from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import DataLoader

from nas4cl.config import Config
from nas4cl.models.config_router import ConfigRouter
from nas4cl.models.feature_stats import ClassFeatureStore
from nas4cl.models.molce_net import MolceNet
from nas4cl.search.space_v2 import MAX_EXPERTS, NUM_SITES, RANKS, StepConfigV2


def apply_supernet_state(
    model: MolceNet,
    snapshot: Dict,
    step: int,
    cfg: Config,
    device: torch.device,
) -> ConfigRouter:
    """Attach elastic banks and load one supernet snapshot's states."""
    model.attach_elastic_banks(cfg.search.bank_size, cfg.search.max_rank, step)
    from nas4cl.engine.aux_losses import maybe_enable_pp3

    maybe_enable_pp3(model, cfg)
    for site, bank_state in zip(model.site_list(), snapshot["banks"]):
        site.elastic_bank.load_state_dict(bank_state)
        site.elastic_bank.to(device)
    router = ConfigRouter(NUM_SITES, cfg.search.bank_size, MAX_EXPERTS, group_bias=cfg.molce.tl2_group_bias).to(device)
    router.load_state_dict(snapshot["router"])
    router.warmup = not cfg.molce.tl1_router
    model.head.load_state_dict(snapshot["head"])
    model.head.to(device)
    return router


def set_candidate_subconfig(
    model: MolceNet, router: ConfigRouter, candidate: StepConfigV2, device: torch.device
) -> torch.Tensor:
    """Compute the config-conditioned mixture and arm the sites.

    Returns the [num_sites, bank] weight matrix (needed again at commit time
    for baking)."""
    if not candidate.has_experts:
        model.set_elastic_config(0, 0, list(candidate.mask), torch.zeros(NUM_SITES, cfg_bank(router)))
        return torch.zeros(NUM_SITES, cfg_bank(router), device=device)
    mask_tensor = torch.tensor(candidate.mask, device=device)
    with torch.no_grad():
        weights = router(candidate.num_experts, candidate.rank, mask_tensor)
    model.set_elastic_config(candidate.num_experts, candidate.rank, list(candidate.mask), weights)
    return weights


def cfg_bank(router: ConfigRouter) -> int:
    return router.bank_size


def finetune_inherited(
    cfg: Config,
    model: MolceNet,
    benchmark,
    train_dataset,
    step: int,
    candidate: StepConfigV2,
    epochs: int,
    device: torch.device,
    store: ClassFeatureStore,
    bank_lr: float = None,  # override the candidate's ft_lr (0.0 = head-only)
) -> None:
    """Short candidate-specific finetune from inherited weights.

    Fixes the one-shot resolution problem (G1 gate): shared supernet weights
    cannot separate configs whose stand-alone gap is ~1 point, but a few
    dedicated epochs restore per-candidate specialization at ~1/8 of the
    stand-alone cost.  Trains the active bank prefix + head only.
    """
    from torch.utils.data import DataLoader

    from nas4cl.engine.trainer import WarmupCosineLR
    from nas4cl.models.backbone import backbone_bn_modules
    from nas4cl.models.cosine_head import masked_cross_entropy
    from nas4cl.utils.seed import seeded_generator, set_random_seeds

    if epochs <= 0:
        return
    set_random_seeds(cfg.seed * 1000 + step, cfg.deterministic)
    seen_classes = benchmark.classes_seen_until(step)
    replay_classes = benchmark.classes_seen_until(step - 1)
    groups = [
        {
            "params": model.elastic_parameters(),
            "lr": candidate.ft_lr if bank_lr is None else bank_lr,
        },
        {"params": [p for p in model.head.parameters() if p.requires_grad], "lr": cfg.molce.head_lr},
    ]
    optimizer = torch.optim.SGD(
        [g for g in groups if g["params"]],
        momentum=cfg.optim.momentum,
        weight_decay=cfg.optim.weight_decay,
    )
    loader = DataLoader(
        benchmark.step_subset(train_dataset, step),
        batch_size=cfg.data.batch_size,
        shuffle=True,
        num_workers=cfg.data.workers,
        pin_memory=True,
        drop_last=True,
        generator=seeded_generator(cfg.seed * 1000 + step),
    )
    iters = len(loader)
    scheduler = WarmupCosineLR(
        optimizer, total_iters=epochs * iters, warmup_iters=min(iters, epochs * iters // 2)
    )
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.optim.amp)
    bn_modules = backbone_bn_modules(model.backbone)
    from nas4cl.engine.aux_losses import KeyMatchingLoss, PP4aRegularizer

    key_loss = KeyMatchingLoss(cfg, store, benchmark, step) if cfg.molce.key_loss_weight > 0 else None
    pp4a = PP4aRegularizer(model) if cfg.molce.pp4a_weight > 0 and cfg.molce.pp3_samples > 0 else None
    use_key = key_loss is not None and candidate.has_experts and (candidate.ft_lr if bank_lr is None else bank_lr) > 0

    for epoch in range(epochs):
        model.train()
        for bn in bn_modules:
            bn.eval()
        for it, (images, targets) in enumerate(loader):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            scheduler.step(epoch * iters + it)
            allowed = torch.full((images.size(0),), step, device=device, dtype=torch.long)
            num_replay = int(round(cfg.cil.replay_ratio * images.size(0)))
            with torch.cuda.amp.autocast(enabled=cfg.optim.amp):
                features = model.features(images, allowed_steps=allowed)
                all_features, all_targets = features, targets
                if num_replay > 0 and replay_classes:
                    rf, rt = store.sample_classes(replay_classes, num_replay)
                    all_features = torch.cat([features, rf.to(features.dtype)])
                    all_targets = torch.cat([targets, rt])
                logits = model.head(all_features)
                loss = masked_cross_entropy(
                    logits.float(), all_targets, seen_classes, cfg.optim.label_smoothing
                )
                if use_key:
                    loss = loss + cfg.molce.key_loss_weight * key_loss(features, targets)
                if pp4a is not None:
                    loss = loss + cfg.molce.pp4a_weight * pp4a.loss()
            assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for g in optimizer.param_groups for p in g["params"]], max_norm=5.0
            )
            scaler.step(optimizer)
            scaler.update()
            if pp4a is not None:
                pp4a.update()
