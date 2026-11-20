"""Train and evaluate ONE incremental step under a StepConfig.

Used identically by candidate evaluation (proxy-val fitness, throwaway
process) and by the orchestrator's commit run (real training + val matrix).
"""

from typing import Dict, List, Optional

import torch
from torch.utils.data import DataLoader

from nas4cl.config import Config
from nas4cl.data.cil_benchmark import CILBenchmark
from nas4cl.engine.trainer import (
    WarmupCosineLR,
    evaluate,
    evaluate_isolated,
    evaluate_soft_routed,
    train_one_epoch_replay,
)
from nas4cl.models.backbone import backbone_bn_modules
from nas4cl.models.feature_stats import ClassFeatureStore
from nas4cl.models.molce_net import MolceNet
from nas4cl.models.step_discriminator import HeadStepRouter
from nas4cl.search.space import StepConfig
from nas4cl.utils.seed import seeded_generator, set_random_seeds


def _class_to_step(benchmark: CILBenchmark) -> torch.Tensor:
    mapping = torch.zeros(benchmark.num_classes, dtype=torch.long)
    for t in range(benchmark.num_steps):
        mapping[benchmark.classes_in_step(t)] = t
    return mapping


def train_step_with_config(
    cfg: Config,
    model: MolceNet,
    store: ClassFeatureStore,
    benchmark: CILBenchmark,
    train_dataset,
    step: int,
    step_config: StepConfig,
    device: torch.device,
) -> None:
    """Adapt the model for ``step`` and train it under ``step_config``.

    Deterministic given (cfg.seed, step): every candidate at a step trains
    from the same RNG state, so fitness differences come from the config.
    """
    set_random_seeds(cfg.seed * 1000 + step, cfg.deterministic)
    new_classes = benchmark.classes_in_step(step)
    seen_classes = benchmark.classes_seen_until(step)
    model.head.mark_active(new_classes)
    if step_config.has_experts:
        model.add_step_experts(step_config.num_experts, step_config.rank, step)

    groups = model.param_groups(
        lrs={
            "expert": step_config.expert_lr,
            "router": cfg.molce.router_lr,
            "bn": cfg.molce.bn_lr,
            "head": cfg.molce.head_lr,
        }
    )
    optimizer = torch.optim.SGD(
        groups, momentum=cfg.optim.momentum, weight_decay=cfg.optim.weight_decay
    )
    train_loader = DataLoader(
        benchmark.step_subset(train_dataset, step),
        batch_size=cfg.data.batch_size,
        shuffle=True,
        num_workers=cfg.data.workers,
        pin_memory=True,
        drop_last=True,
        generator=seeded_generator(cfg.seed * 1000 + step),
    )
    iters = len(train_loader)
    scheduler = WarmupCosineLR(
        optimizer,
        total_iters=step_config.epochs * iters,
        warmup_iters=min(cfg.optim.warmup_epochs, step_config.epochs // 2) * iters,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.optim.amp)
    bn_modules = backbone_bn_modules(model.backbone)

    for epoch in range(step_config.epochs):
        train_one_epoch_replay(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            seen_classes=seen_classes,
            replay_classes=benchmark.classes_seen_until(step - 1),
            feature_store=store,
            replay_ratio=cfg.cil.replay_ratio,
            label_smoothing=cfg.optim.label_smoothing,
            scheduler=scheduler,
            epoch_start_iter=epoch * iters,
            bn_eval_modules=bn_modules,
            amp=cfg.optim.amp,
            allowed_step=step if step_config.has_experts else None,
            dual_view=step_config.dual_view and step_config.has_experts,
        )


def pp4b_router(cfg: Config, store: ClassFeatureStore, benchmark: CILBenchmark, step: int, path=None):
    """PP4b classifier over classes seen until ``step``; cached at ``path`` so that the main process
    trains it once per step and every candidate worker (and the commit) scores with the same weights."""
    from pathlib import Path

    from nas4cl.models.step_discriminator import GaussianReplayRouter

    seen = benchmark.classes_seen_until(step)
    state = None
    if path is not None and Path(path).exists():
        state = torch.load(path, map_location="cpu")
    if state is None:
        state = GaussianReplayRouter.train_state(store, seen, seed=cfg.seed * 1000 + step,
                                                 epochs=cfg.molce.pp4b_epochs, samples=cfg.molce.pp4b_samples)
        if path is not None:
            tmp = Path(str(path) + ".tmp")
            torch.save(state, tmp)
            tmp.replace(path)
    return GaussianReplayRouter(store, _class_to_step(benchmark), seen, state)


def evaluate_step_config(
    cfg: Config,
    model: MolceNet,
    benchmark: CILBenchmark,
    eval_loaders: List[DataLoader],
    step: int,
    step_config: StepConfig,
    device: torch.device,
    store: Optional[ClassFeatureStore] = None,
    pp4b_path=None,
    expert_keys=None,
) -> Dict:
    """Evaluate steps 0..step under the config's routing policy.

    Returns per-step accuracies, sample counts, the sample-weighted seen
    accuracy, and per-step routing accuracy where applicable.
    """
    if cfg.molce.step_router == "stick":
        # Gaussian keys in every expert space, stick-breaking task identity.
        assert store is not None and expert_keys is not None, "step_router=stick needs both key stores"
        from nas4cl.engine.trainer import evaluate_stick_routed
        from nas4cl.models.step_discriminator import FecamStepRouter

        c2s = _class_to_step(benchmark)
        router0 = FecamStepRouter(store, c2s, benchmark.classes_seen_until(step),
                                  cfg.molce.fecam_a1, cfg.molce.fecam_a2)
        experts = {
            s: expert_keys.router(s, [c for c in benchmark.classes_seen_until(step)
                                      if int(c2s[c]) >= s], c2s, cfg.molce.fecam_a1, cfg.molce.fecam_a2, device)
            for s in range(1, step)
        }
        accs, counts, route_accs = [], [], {}
        for k in range(step + 1):
            acc, num, hit = evaluate_stick_routed(
                model, router0, experts, eval_loaders[k], device, true_step=k, newest_step=step,
                tau=cfg.molce.stick_tau, beta=cfg.molce.stick_beta, fuse_weight=cfg.molce.fuse_weight,
                fuse_tau=cfg.molce.fuse_tau, amp=cfg.optim.amp, mix_T=cfg.molce.stick_mix_T,
            )
            accs.append(acc)
            counts.append(num)
            route_accs[k] = hit
        total = sum(counts)
        return {"seen_acc": sum(a * n for a, n in zip(accs, counts)) / total, "per_step_acc": accs,
                "counts": counts, "route_acc": route_accs}
    if cfg.molce.step_router in ("fecam", "pp4b"):
        # FeCAM / PP4b router (+ optional fusion) on every step's loader.
        assert store is not None, "step_router=fecam/pp4b needs the feature store"
        from nas4cl.engine.trainer import evaluate_fecam_routed
        from nas4cl.models.step_discriminator import FecamStepRouter

        if cfg.molce.step_router == "pp4b":
            fecam = pp4b_router(cfg, store, benchmark, step, pp4b_path)
        else:
            fecam = FecamStepRouter(store, _class_to_step(benchmark), benchmark.classes_seen_until(step),
                                    cfg.molce.fecam_a1, cfg.molce.fecam_a2, cfg.molce.posterior_tau)
        accs, counts, route_accs = [], [], {}
        for k in range(step + 1):
            acc, num, hit = evaluate_fecam_routed(
                model, fecam, eval_loaders[k], device, true_step=k, routing=step_config.routing,
                newest_step=step, fuse_weight=cfg.molce.fuse_weight, fuse_tau=cfg.molce.fuse_tau,
                amp=cfg.optim.amp, restrict_to_step=cfg.molce.restrict_to_step,
                rescore_topk=cfg.molce.rescore_topk, rescore_beta=cfg.molce.rescore_beta,
            )
            accs.append(acc)
            counts.append(num)
            route_accs[k] = hit
        total = sum(counts)
        return {
            "seen_acc": sum(a * n for a, n in zip(accs, counts)) / total,
            "per_step_acc": accs,
            "counts": counts,
            "route_acc": route_accs,
        }
    router = HeadStepRouter(model.head, _class_to_step(benchmark))
    any_experts = any(
        site.num_experts > 0 or site.elastic_bank is not None
        for site in model.sites.values()
    )
    accs, counts, route_accs = [], [], {}
    for k in range(step + 1):
        if not any_experts:
            acc, num = evaluate(model, eval_loaders[k], device, amp=cfg.optim.amp)
        elif step_config.routing == "hard":
            acc, num, hit = evaluate_isolated(
                model, router, eval_loaders[k], device, true_step=k, amp=cfg.optim.amp
            )
            route_accs[k] = hit
        else:
            acc, num, hit = evaluate_soft_routed(
                model,
                router,
                eval_loaders[k],
                device,
                true_step=k,
                amp=cfg.optim.amp,
                keep_only_step=step if step_config.routing == "newest" else None,
            )
            route_accs[k] = hit
        accs.append(acc)
        counts.append(num)
    total = sum(counts)
    seen_acc = sum(a * n for a, n in zip(accs, counts)) / total
    return {
        "seen_acc": seen_acc,
        "per_step_acc": accs,
        "counts": counts,
        "route_acc": route_accs,
    }


def candidate_fitness(
    cfg: Config, proxy_seen_acc: float, step_config: StepConfig
) -> float:
    """CLEAS-style objective: accuracy minus a parameter-growth penalty."""
    penalty = cfg.search.alpha_param_penalty * step_config.added_params() / 1.0e6
    return proxy_seen_acc - penalty
