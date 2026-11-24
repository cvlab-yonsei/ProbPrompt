"""The class-incremental loop shared by all strategies.

Per-step ordering (the #1 hand-rolled-CIL bug is doing 2/3 backwards):
    1) get the step's classes
    2) adapt the model  (mark head classes active, add experts)
    3) (re)build the optimizer from the CURRENT trainable parameters
    4) train on the step's data only (masked CE; optionally with Gaussian
       feature replay — Track B — and step-isolated experts — Track C)
    5) step-end hooks (freeze experts, update feature statistics, fit the
       step discriminator)
    6) fill accuracy-matrix row t, log, checkpoint

Step 0 is never trained here: a base checkpoint from scripts/train_base.py is
required, so every strategy starts from the identical base backbone.
"""

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from nas4cl.config import Config
from nas4cl.data.cil_benchmark import CILBenchmark
from nas4cl.data.factory import build_datasets, class_order_for
from nas4cl.data.transforms import eval_transform, train_transform
from nas4cl.engine.trainer import (
    WarmupCosineLR,
    evaluate,
    evaluate_isolated,
    evaluate_soft_routed,
    extract_features,
    train_one_epoch,
    train_one_epoch_replay,
)
from nas4cl.metrics.matrix import AccuracyMatrix
from nas4cl.models.backbone import (
    backbone_bn_modules,
    build_resnet18,
    freeze_backbone,
    unfreeze_backbone_part,
)
from nas4cl.models.cosine_head import IncrementalCosineHead
from nas4cl.models.feature_stats import ClassFeatureStore
from nas4cl.models.molce_net import MolceNet, resolve_sites
from nas4cl.models.moe_locon import replace_with_molce
from nas4cl.models.step_discriminator import (
    HeadStepRouter,
    PrototypeStepRouter,
    StepDiscriminator,
)
from nas4cl.utils.logger import ExperimentDir
from nas4cl.utils.misc import count_parameters, load_checkpoint, save_checkpoint
from nas4cl.utils.seed import seeded_generator, set_random_seeds

STRATEGIES = ("molce", "finetune", "frozen_head")


def build_model(cfg: Config, device: torch.device) -> MolceNet:
    """Build the strategy's model, loading the base checkpoint BEFORE any
    site replacement (so plain-resnet checkpoint keys match)."""
    strategy = cfg.model.strategy
    assert strategy in STRATEGIES, f"unknown strategy '{strategy}'"
    backbone = build_resnet18(cifar_stem=cfg.model.cifar_stem)
    head = IncrementalCosineHead(512, cfg.cil.num_classes)

    assert cfg.model.base_ckpt, "model.base_ckpt is required (train it with scripts/train_base.py)"
    state = load_checkpoint(cfg.model.base_ckpt)
    plain = MolceNet(backbone, head, sites={})
    plain.load_state_dict(state["model"], strict=True)

    sites: Dict = {}
    if strategy == "molce":
        sites = replace_with_molce(
            backbone,
            resolve_sites(cfg.molce.sites),
            top_k=cfg.molce.top_k,
            alpha=cfg.molce.alpha,
            new_expert_bias=cfg.molce.new_expert_bias,
        )
        freeze_backbone(backbone, bn_affine_trainable=cfg.model.bn_affine_trainable)
    elif strategy == "frozen_head":
        freeze_backbone(backbone, bn_affine_trainable=False)
    # finetune: everything stays trainable

    if strategy in ("molce", "frozen_head") and cfg.model.bb_adapt != "none":
        unfreeze_backbone_part(backbone, cfg.model.bb_adapt)

    return MolceNet(backbone, head, sites).to(device)


def _build_optimizer(cfg: Config, model: MolceNet) -> torch.optim.Optimizer:
    if cfg.model.strategy == "molce":
        groups = model.param_groups(
            lrs={
                "expert": cfg.molce.expert_lr,
                "router": cfg.molce.router_lr,
                "bn": cfg.molce.bn_lr,
                "head": cfg.molce.head_lr,
                "bb": cfg.model.bb_lr,
            }
        )
    else:
        bb_params = [p for p in model.backbone.parameters() if p.requires_grad]
        bb_ids = {id(p) for p in bb_params}
        rest = [p for p in model.parameters() if p.requires_grad and id(p) not in bb_ids]
        groups = [{"params": rest, "lr": cfg.optim.lr}]
        if bb_params:
            groups.append({"params": bb_params, "lr": cfg.model.bb_lr})
    groups = [g for g in groups if g["params"]]
    assert groups, "no trainable parameters"
    return torch.optim.SGD(
        groups, momentum=cfg.optim.momentum, weight_decay=cfg.optim.weight_decay
    )


def _bn_eval_modules(cfg: Config, model: MolceNet) -> Sequence[nn.Module]:
    """Frozen-backbone strategies must not update BN running statistics."""
    if cfg.model.strategy in ("molce", "frozen_head"):
        return backbone_bn_modules(model.backbone)
    return ()


def _step_end_bookkeeping(
    cfg: Config,
    model: MolceNet,
    benchmark: CILBenchmark,
    datasets: Dict,
    step: int,
    device: torch.device,
    store: Optional[ClassFeatureStore],
    discriminator: Optional[StepDiscriminator],
    exp: ExperimentDir,
) -> None:
    """Extract this step's features once; feed statistics and the discriminator.

    Statistics space (``cil.replay_space``):
    - "bypass": pure frozen path — stable across the whole run.
    - "deployed": through this step's experts — matches what correctly-routed
      samples of these classes look like at eval time (N1 fix).
    The discriminator always fits bypass features (its input space at eval).
    """
    if store is None and discriminator is None:
        return
    loader = DataLoader(
        benchmark.step_subset(datasets["train_eval"], step),
        batch_size=cfg.data.eval_batch_size,
        shuffle=False,
        num_workers=cfg.data.workers,
        pin_memory=True,
    )
    deployed = cfg.cil.replay_space == "deployed" and model.sites
    features, labels = extract_features(
        model,
        loader,
        device,
        amp=cfg.optim.amp,
        bypass=not deployed,
        allowed_step=step if deployed else None,
    )
    if store is not None:
        for c in benchmark.classes_in_step(step):
            store.update(c, features[labels == c])
    if discriminator is not None:
        bypass_features = features
        if deployed:
            bypass_features, _ = extract_features(model, loader, device, amp=cfg.optim.amp)
        mse = discriminator.fit_step(bypass_features, epochs=cfg.molce.disc_epochs)
        exp.info(f"step {step} discriminator AE fitted (final mse {mse:.5f})")


def run_cil(cfg: Config) -> Dict:
    # base_ckpt may contain a "{seed}" placeholder so one config serves all seeds.
    cfg.model.base_ckpt = cfg.model.base_ckpt.format(seed=cfg.seed)
    set_random_seeds(cfg.seed, cfg.deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp = ExperimentDir(cfg.results_root, cfg.exp_name, cfg.seed)
    exp.save_config(cfg)

    assert cfg.molce.isolation in (
        "none", "discriminator", "prototype", "head", "soft_head", "newest_soft"
    )
    assert cfg.cil.replay_space in ("bypass", "deployed")
    # Prototype routing compares bypass features to stored means, so its means
    # must live in bypass space.
    assert not (
        cfg.cil.replay_space == "deployed" and cfg.molce.isolation == "prototype"
    ), "deployed-space statistics are incompatible with the prototype router"
    use_replay = cfg.cil.feature_replay
    use_isolation = cfg.molce.isolation != "none" and cfg.model.strategy == "molce"
    # The prototype router needs class statistics even without feature replay.
    need_store = use_replay or cfg.molce.isolation == "prototype"

    datasets = build_datasets(cfg)
    benchmark = CILBenchmark(
        num_classes=cfg.cil.num_classes,
        num_base=cfg.cil.num_base,
        num_inc=cfg.cil.num_inc,
        seed=cfg.seed,
    )
    exp.save_json("split.json", benchmark.to_json())

    model = build_model(cfg, device)
    base_state = load_checkpoint(cfg.model.base_ckpt)
    assert sorted(base_state["classes"]) == sorted(benchmark.classes_in_step(0)), (
        "base checkpoint was trained on different base classes (seed mismatch?)"
    )

    from nas4cl.models.feature_stats import make_store

    store = make_store(cfg, device) if need_store else None
    discriminator = (
        StepDiscriminator(512, cfg.molce.disc_hidden).to(device)
        if cfg.molce.isolation == "discriminator"
        else None
    )
    class_to_step = torch.zeros(cfg.cil.num_classes, dtype=torch.long)
    for t in range(benchmark.num_steps):
        class_to_step[benchmark.classes_in_step(t)] = t
    if cfg.molce.isolation == "prototype":
        step_router = PrototypeStepRouter(store, class_to_step)
    elif cfg.molce.isolation in ("head", "soft_head", "newest_soft"):
        step_router = HeadStepRouter(model.head, class_to_step)
    else:
        step_router = discriminator

    val_loaders: List[DataLoader] = [
        DataLoader(
            benchmark.step_subset(datasets["val"], t),
            batch_size=cfg.data.eval_batch_size,
            shuffle=False,
            num_workers=cfg.data.workers,
            pin_memory=True,
        )
        for t in range(benchmark.num_steps)
    ]

    matrix = AccuracyMatrix(benchmark.num_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.optim.amp)

    for step in range(benchmark.num_steps):
        new_classes = benchmark.classes_in_step(step)
        seen_classes = benchmark.classes_seen_until(step)
        model.head.mark_active(new_classes)
        sdc_enabled = (
            cfg.cil.sdc and use_replay and cfg.model.bb_adapt != "none" and step > 0
        )
        # Prototype protection is the no-replay fallback; with feature replay
        # the old prototypes keep training safely against sampled features.
        if cfg.cil.freeze_old_prototypes and not use_replay and step > 0:
            model.head.set_frozen_classes(benchmark.classes_seen_until(step - 1))

        if step > 0:
            if cfg.model.strategy == "molce" and not (cfg.molce.fixed_pool and step > 1):
                model.add_step_experts(cfg.molce.experts_per_step, cfg.molce.rank, step)

            if sdc_enabled:
                # Pre-adaptation embedding of the step's data — the drift
                # reference for Semantic Drift Compensation after training.
                sdc_loader = DataLoader(
                    benchmark.step_subset(datasets["train_eval"], step),
                    batch_size=cfg.data.eval_batch_size,
                    shuffle=False,
                    num_workers=cfg.data.workers,
                    pin_memory=True,
                )
                sdc_old_features, _ = extract_features(model, sdc_loader, device, amp=cfg.optim.amp)

            optimizer = _build_optimizer(cfg, model)  # AFTER model adaptation
            train_loader = DataLoader(
                benchmark.step_subset(datasets["train"], step),
                batch_size=cfg.data.batch_size,
                shuffle=True,
                num_workers=cfg.data.workers,
                pin_memory=True,
                drop_last=True,
                generator=seeded_generator(cfg.seed * 1000 + step),
            )
            iters_per_epoch = len(train_loader)
            scheduler = WarmupCosineLR(
                optimizer,
                total_iters=cfg.cil.epochs_step * iters_per_epoch,
                warmup_iters=min(cfg.optim.warmup_epochs, cfg.cil.epochs_step // 2) * iters_per_epoch,
            )
            for epoch in range(cfg.cil.epochs_step):
                if use_replay:
                    loss, acc = train_one_epoch_replay(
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
                        epoch_start_iter=epoch * iters_per_epoch,
                        bn_eval_modules=_bn_eval_modules(cfg, model),
                        amp=cfg.optim.amp,
                        allowed_step=step if use_isolation else None,
                        dual_view=cfg.cil.dual_view,
                    )
                else:
                    loss_classes = new_classes if cfg.cil.loss_mask == "new" else seen_classes
                    loss, acc = train_one_epoch(
                        model,
                        train_loader,
                        optimizer,
                        scaler,
                        device,
                        loss_classes=loss_classes,
                        label_smoothing=cfg.optim.label_smoothing,
                        scheduler=scheduler,
                        epoch_start_iter=epoch * iters_per_epoch,
                        bn_eval_modules=_bn_eval_modules(cfg, model),
                        amp=cfg.optim.amp,
                        allowed_step=step if use_isolation else None,
                    )
                exp.info(f"step {step} epoch {epoch + 1}/{cfg.cil.epochs_step} loss {loss:.4f} acc {acc:.4f}")

            if cfg.model.strategy == "molce":
                if use_isolation:
                    model.freeze_experts_of_step(step)  # a step's experts are final
                elif cfg.molce.freeze_top_use > 0:
                    frozen = model.freeze_step_experts(cfg.molce.freeze_top_use)
                    exp.info(f"step {step} frozen experts: {frozen}")

            if sdc_enabled:
                sdc_new_features, _ = extract_features(model, sdc_loader, device, amp=cfg.optim.amp)
                drift = (sdc_new_features - sdc_old_features).norm(dim=1).mean()
                store.apply_drift(sdc_old_features, sdc_new_features, cfg.cil.sdc_sigma_scale)
                exp.info(f"step {step} SDC applied (mean feature drift {drift:.4f})")

        _step_end_bookkeeping(
            cfg, model, benchmark, datasets, step, device, store, discriminator, exp
        )

        disc_acc: Dict[int, float] = {}
        for k in range(step + 1):
            if use_isolation and cfg.molce.isolation in ("soft_head", "newest_soft"):
                acc, num, step_hit = evaluate_soft_routed(
                    model,
                    step_router,
                    val_loaders[k],
                    device,
                    true_step=k,
                    amp=cfg.optim.amp,
                    keep_only_step=step if cfg.molce.isolation == "newest_soft" else None,
                )
                disc_acc[k] = step_hit
            elif use_isolation:
                acc, num, step_hit = evaluate_isolated(
                    model, step_router, val_loaders[k], device, true_step=k, amp=cfg.optim.amp
                )
                disc_acc[k] = step_hit
            else:
                acc, num = evaluate(model, val_loaders[k], device, amp=cfg.optim.amp)
            matrix.record(step, k, acc, num)

        record = matrix.step_record(step)
        record["extra_params"] = model.extra_parameter_count() if model.sites else 0
        record["trainable_params"] = count_parameters(model, trainable_only=True)
        if use_isolation:
            record["disc_step_acc"] = disc_acc
        exp.append_metrics(record)
        exp.info(
            f"[step {step}] seen_acc {record['seen_acc']:.4f} "
            f"avg_inc_acc {record['avg_inc_acc']:.4f} forgetting {record['forgetting']}"
            + (f" disc_acc {disc_acc}" if use_isolation else "")
        )
        save_checkpoint(
            exp.ckpt_path(f"step{step}.pth"),
            {
                "model": model.state_dict(),
                "step": step,
                "molce_state": model.molce_state() if model.sites else {},
                "split": benchmark.to_json(),
                "feature_store": store.state_dict() if store is not None else None,
                "discriminator": discriminator.state_dict() if discriminator is not None else None,
            },
        )

    summary = {
        "final": True,
        "avg_inc_acc": matrix.avg_inc_acc(),
        "last_seen_acc": matrix.seen_acc(benchmark.num_steps - 1),
        "final_forgetting": matrix.forgetting(benchmark.num_steps - 1),
    }
    exp.append_metrics(summary)
    exp.save_json("acc_matrix.json", matrix.to_json())
    exp.info(f"DONE avg_inc_acc={summary['avg_inc_acc']:.4f} last={summary['last_seen_acc']:.4f}")
    return summary
