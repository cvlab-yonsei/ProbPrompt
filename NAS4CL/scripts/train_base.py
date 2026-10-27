"""Train the base model: ResNet-18 + cosine head on the base-50 classes
(or all 100 for the joint oracle), from scratch.  Supports optional DDP via
``torchrun --nproc_per_node=N scripts/train_base.py ...``.

The saved checkpoint is the required starting point of every CIL run
(config key ``model.base_ckpt``).

Usage:
    python scripts/train_base.py --config configs/base50.yaml [key=value ...]
    torchrun --nproc_per_node=4 scripts/train_base.py --config configs/base50.yaml
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from nas4cl.config import load_config
from nas4cl.data.cil_benchmark import CILBenchmark
from nas4cl.data.factory import build_datasets, class_order_for
from nas4cl.data.transforms import eval_transform, train_transform
from nas4cl.engine.trainer import WarmupCosineLR, evaluate, train_one_epoch
from nas4cl.models.backbone import build_resnet18
from nas4cl.models.cosine_head import IncrementalCosineHead
from nas4cl.models.molce_net import MolceNet
from nas4cl.utils.logger import ExperimentDir
from nas4cl.utils.misc import save_checkpoint
from nas4cl.utils.seed import seeded_generator, set_random_seeds


def _rotate_batch(images: "torch.Tensor") -> tuple:
    """Per-sample random 90-degree rotations; returns (rotated, labels [B])."""
    labels = torch.randint(0, 4, (images.size(0),), device=images.device)
    rotated = torch.empty_like(images)
    for k in range(4):
        mask = labels == k
        if bool(mask.any()):
            rotated[mask] = torch.rot90(images[mask], k, dims=(2, 3))
    return rotated, labels


def train_one_epoch_ssl(
    model,
    loader,
    optimizer,
    scaler,
    device,
    loss_classes,
    label_smoothing,
    scheduler,
    epoch_start_iter,
    amp,
    mixup_alpha,
    rot_weight,
):
    """Classification (with mixup) + rotation-prediction auxiliary loss."""
    import torch.nn.functional as F

    from nas4cl.models.cosine_head import masked_cross_entropy
    from nas4cl.utils.misc import AverageMeter

    model.train()
    loss_meter, acc_meter = AverageMeter(), AverageMeter()
    for it, (images, targets) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        scheduler.step(epoch_start_iter + it)

        rot_images, rot_labels = _rotate_batch(images)
        mixed_targets = None
        if mixup_alpha > 0.0:
            lam = float(torch.distributions.Beta(mixup_alpha, mixup_alpha).sample())
            perm = torch.randperm(images.size(0), device=device)
            images = lam * images + (1.0 - lam) * images[perm]
            mixed_targets, mix_lam = targets[perm], lam

        with torch.cuda.amp.autocast(enabled=amp):
            logits, rot_logits = model(images, rot_images)
            if mixed_targets is None:
                cls_loss = masked_cross_entropy(logits.float(), targets, loss_classes, label_smoothing)
            else:
                cls_loss = mix_lam * masked_cross_entropy(
                    logits.float(), targets, loss_classes, label_smoothing
                ) + (1.0 - mix_lam) * masked_cross_entropy(
                    logits.float(), mixed_targets, loss_classes, label_smoothing
                )
            loss = cls_loss + rot_weight * F.cross_entropy(rot_logits.float(), rot_labels)
        assert torch.isfinite(loss)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        with torch.no_grad():
            correct = (logits.argmax(dim=1) == targets).float().mean().item()
        loss_meter.update(loss.item(), images.size(0))
        acc_meter.update(correct, images.size(0))
    return loss_meter.avg, acc_meter.avg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*", help="key=value config overrides")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)

    distributed = "RANK" in os.environ
    if distributed:
        dist.init_process_group("nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        local_rank = 0
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_main = local_rank == 0 and (not distributed or dist.get_rank() == 0)

    set_random_seeds(cfg.seed, cfg.deterministic)
    exp = ExperimentDir(cfg.results_root, cfg.exp_name, cfg.seed) if is_main else None
    if exp:
        exp.save_config(cfg)

    datasets = build_datasets(cfg)
    benchmark = CILBenchmark(
        num_classes=cfg.cil.num_classes,
        num_base=cfg.cil.num_base,
        num_inc=cfg.cil.num_inc if cfg.cil.num_base < cfg.cil.num_classes else 5,
        seed=cfg.seed,
        class_order=class_order_for(cfg),
    )
    base_classes = benchmark.classes_in_step(0)
    if exp:
        exp.save_json("split.json", benchmark.to_json())
        exp.info(f"training base model on {len(base_classes)} classes")

    train_subset = benchmark.step_subset(datasets["train"], 0)
    val_subset = benchmark.step_subset(datasets["val"], 0)

    sampler = DistributedSampler(train_subset, shuffle=True, seed=cfg.seed) if distributed else None
    train_loader = DataLoader(
        train_subset,
        batch_size=cfg.data.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=cfg.data.workers,
        pin_memory=True,
        drop_last=True,
        generator=seeded_generator(cfg.seed),
        persistent_workers=cfg.data.workers > 0,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=cfg.data.eval_batch_size,
        shuffle=False,
        num_workers=cfg.data.workers,
        pin_memory=True,
    )

    backbone = build_resnet18(cifar_stem=cfg.model.cifar_stem)
    head = IncrementalCosineHead(512, cfg.cil.num_classes)
    head.mark_active(base_classes)
    net = MolceNet(backbone, head, sites={}).to(device)
    raw_model = net

    class _SSLWrap(torch.nn.Module):
        """MolceNet + rotation head so BOTH losses run through one DDP forward
        (calling raw submodules outside the wrapper would skip grad sync)."""

        def __init__(self, inner: MolceNet) -> None:
            super().__init__()
            self.inner = inner
            self.rot_head = torch.nn.Linear(512, 4)

        def forward(self, images, rot_images=None):
            logits = self.inner(images)
            if rot_images is None:
                return logits
            return logits, self.rot_head(self.inner.features(rot_images))

    use_ssl = cfg.optim.ssl_rot_weight > 0.0
    model = _SSLWrap(net).to(device) if use_ssl else net
    if distributed:
        model = DDP(model, device_ids=[local_rank])

    optimizer = torch.optim.SGD(
        [{"params": model.parameters(), "lr": cfg.optim.lr}],
        momentum=cfg.optim.momentum,
        weight_decay=cfg.optim.weight_decay,
    )
    iters_per_epoch = len(train_loader)
    scheduler = WarmupCosineLR(
        optimizer,
        total_iters=cfg.cil.epochs_base * iters_per_epoch,
        warmup_iters=cfg.optim.warmup_epochs * iters_per_epoch,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.optim.amp)

    best_acc = 0.0
    for epoch in range(cfg.cil.epochs_base):
        if sampler is not None:
            sampler.set_epoch(epoch)
        if use_ssl:
            loss, train_acc = train_one_epoch_ssl(
                model,
                train_loader,
                optimizer,
                scaler,
                device,
                loss_classes=base_classes,
                label_smoothing=cfg.optim.label_smoothing,
                scheduler=scheduler,
                epoch_start_iter=epoch * iters_per_epoch,
                amp=cfg.optim.amp,
                mixup_alpha=cfg.optim.mixup_alpha,
                rot_weight=cfg.optim.ssl_rot_weight,
            )
        else:
            loss, train_acc = train_one_epoch(
                model,
                train_loader,
                optimizer,
                scaler,
                device,
                loss_classes=base_classes,
                label_smoothing=cfg.optim.label_smoothing,
                scheduler=scheduler,
                epoch_start_iter=epoch * iters_per_epoch,
                amp=cfg.optim.amp,
                mixup_alpha=cfg.optim.mixup_alpha,
            )
        if exp:
            exp.info(f"epoch {epoch + 1}/{cfg.cil.epochs_base} loss {loss:.4f} train_acc {train_acc:.4f}")
        if is_main and (epoch + 1) % 10 == 0 or is_main and epoch + 1 == cfg.cil.epochs_base:
            val_acc, _ = evaluate(raw_model, val_loader, device, amp=cfg.optim.amp)
            exp.info(f"epoch {epoch + 1} val_acc {val_acc:.4f}")
            exp.append_metrics({"epoch": epoch + 1, "loss": loss, "val_acc": val_acc})
            state = {
                "model": raw_model.state_dict(),
                "classes": base_classes,
                "split": benchmark.to_json(),
                "epoch": epoch + 1,
                "val_acc": val_acc,
            }
            save_checkpoint(exp.ckpt_path("last.pth"), state)
            if val_acc > best_acc:
                best_acc = val_acc
                save_checkpoint(exp.ckpt_path("best.pth"), state)

    if exp:
        exp.info(f"DONE best val_acc {best_acc:.4f}; ckpt: {exp.ckpt_path('best.pth')}")
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
