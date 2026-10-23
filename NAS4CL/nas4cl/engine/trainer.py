"""Generic train/eval loops: AMP, per-iteration warmup+cosine LR, BN-eval hook."""

import math
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from nas4cl.models.cosine_head import masked_cross_entropy
from nas4cl.utils.misc import AverageMeter


class WarmupCosineLR:
    """Per-iteration linear warmup then cosine decay, scaling each group's base_lr."""

    def __init__(self, optimizer: torch.optim.Optimizer, total_iters: int, warmup_iters: int) -> None:
        assert total_iters > 0 and 0 <= warmup_iters < total_iters, (
            f"bad schedule: total={total_iters}, warmup={warmup_iters}"
        )
        self.optimizer = optimizer
        self.total_iters = total_iters
        self.warmup_iters = warmup_iters
        for group in optimizer.param_groups:
            group.setdefault("base_lr", group["lr"])

    def step(self, iteration: int) -> float:
        if iteration < self.warmup_iters:
            factor = (iteration + 1) / self.warmup_iters
        else:
            progress = (iteration - self.warmup_iters) / (self.total_iters - self.warmup_iters)
            factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        for group in self.optimizer.param_groups:
            group["lr"] = group["base_lr"] * factor
        return factor


def train_one_epoch(
    model: nn.Module,
    loader: Iterable,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    loss_classes: Sequence[int],
    label_smoothing: float,
    scheduler: Optional[WarmupCosineLR] = None,
    epoch_start_iter: int = 0,
    bn_eval_modules: Sequence[nn.Module] = (),
    amp: bool = True,
    mixup_alpha: float = 0.0,
    allowed_step: Optional[int] = None,
) -> Tuple[float, float]:
    """One epoch of masked-CE training.

    Args:
        loss_classes: class subset defining the CE support (replay-free: the
            current step's classes).
        bn_eval_modules: BN modules to force into eval() after model.train()
            (frozen-backbone strategies must not update running statistics).
        mixup_alpha: Beta(alpha, alpha) mixup on inputs; loss becomes
            ``lam*CE(y) + (1-lam)*CE(y[perm])`` so it composes with masked CE.

    Returns:
        (mean loss, mean top-1 accuracy over ``loss_classes`` samples).
    """
    model.train()
    for bn in bn_eval_modules:
        bn.eval()

    loss_meter, acc_meter = AverageMeter(), AverageMeter()
    for it, (images, targets) in enumerate(loader):
        images = images.to(device, non_blocking=True)  # [B, 3, 224, 224]
        targets = targets.to(device, non_blocking=True)  # [B]
        if scheduler is not None:
            scheduler.step(epoch_start_iter + it)

        mixed_targets = None
        if mixup_alpha > 0.0:
            lam = float(torch.distributions.Beta(mixup_alpha, mixup_alpha).sample())
            perm = torch.randperm(images.size(0), device=device)
            images = lam * images + (1.0 - lam) * images[perm]
            mixed_targets, mix_lam = targets[perm], lam

        forward_kwargs = {}
        if allowed_step is not None:
            forward_kwargs["allowed_steps"] = torch.full(
                (images.size(0),), allowed_step, device=device, dtype=torch.long
            )

        with torch.cuda.amp.autocast(enabled=amp):
            logits = model(images, **forward_kwargs)  # [B, num_classes]
            if mixed_targets is None:
                loss = masked_cross_entropy(logits.float(), targets, loss_classes, label_smoothing)
            else:
                loss = mix_lam * masked_cross_entropy(
                    logits.float(), targets, loss_classes, label_smoothing
                ) + (1.0 - mix_lam) * masked_cross_entropy(
                    logits.float(), mixed_targets, loss_classes, label_smoothing
                )
        assert torch.isfinite(loss), f"non-finite loss at iter {it}"

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        with torch.no_grad():
            correct = (logits.argmax(dim=1) == targets).float().mean().item()
        loss_meter.update(loss.item(), images.size(0))
        acc_meter.update(correct, images.size(0))
    return loss_meter.avg, acc_meter.avg


def train_one_epoch_replay(
    model: nn.Module,
    loader: Iterable,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    seen_classes: Sequence[int],
    replay_classes: Sequence[int],
    feature_store,
    replay_ratio: float,
    label_smoothing: float,
    scheduler: Optional[WarmupCosineLR] = None,
    epoch_start_iter: int = 0,
    bn_eval_modules: Sequence[nn.Module] = (),
    amp: bool = True,
    allowed_step: Optional[int] = None,
    dual_view: bool = False,
) -> Tuple[float, float]:
    """One epoch with Gaussian feature replay (Track B).

    Real images produce features through the (possibly expert-carrying) model;
    old classes contribute sampled pseudo-features from ``feature_store``.
    The head trains on both with a seen-masked CE, so new-vs-old calibration
    is learned directly instead of being frozen around (Track B replaces the
    freeze_old_prototypes workaround).

    Args:
        replay_classes: classes to replay (typically all previously seen).
        replay_ratio: replayed features per real sample.
        allowed_step: if set, real samples route only to this step's experts
            (Track C isolation during training).
    """
    model.train()
    for bn in bn_eval_modules:
        bn.eval()

    loss_meter, acc_meter = AverageMeter(), AverageMeter()
    for it, (images, targets) in enumerate(loader):
        images = images.to(device, non_blocking=True)  # [B, 3, 224, 224]
        targets = targets.to(device, non_blocking=True)  # [B]
        if scheduler is not None:
            scheduler.step(epoch_start_iter + it)
        steps = None
        if allowed_step is not None:
            steps = torch.full((images.size(0),), allowed_step, device=device, dtype=torch.long)

        num_replay = int(round(replay_ratio * images.size(0)))
        with torch.cuda.amp.autocast(enabled=amp):
            real_features = model.features(images, allowed_steps=steps)  # [B, 512]
            all_features, all_targets = real_features, targets
            if dual_view:
                # Frozen backbone + BN in eval => bypass features carry no
                # gradient to any trainable parameter; treat them as constants.
                with torch.no_grad():
                    bypass_view = model.features(images, bypass=True)
                all_features = torch.cat([all_features, bypass_view.to(real_features.dtype)])
                all_targets = torch.cat([all_targets, targets])
            if num_replay > 0 and replay_classes:
                replay_features, replay_targets = feature_store.sample_classes(
                    replay_classes, num_replay
                )
                all_features = torch.cat([all_features, replay_features.to(real_features.dtype)])
                all_targets = torch.cat([all_targets, replay_targets])
            logits = model.head(all_features)  # [B+R, num_classes]
            loss = masked_cross_entropy(logits.float(), all_targets, seen_classes, label_smoothing)
        assert torch.isfinite(loss), f"non-finite loss at iter {it}"

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            [p for g in optimizer.param_groups for p in g["params"]], max_norm=5.0
        )
        scaler.step(optimizer)
        scaler.update()

        with torch.no_grad():
            correct = (logits.argmax(dim=1) == all_targets).float().mean().item()
        loss_meter.update(loss.item(), all_targets.size(0))
        acc_meter.update(correct, all_targets.size(0))
    return loss_meter.avg, acc_meter.avg


@torch.no_grad()
def extract_features(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp: bool = True,
    bypass: bool = True,
    allowed_step: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """GAP features for a whole loader.

    Default is the expert-bypass path; with ``bypass=False, allowed_step=t``
    the features go through step-t's experts — the deployment feature space of
    correctly-routed step-t samples.

    Returns:
        (features [N, 512] fp32, labels [N]) — kept on ``device``.
    """
    model.eval()
    features, labels = [], []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        steps = None
        if allowed_step is not None:
            steps = torch.full((images.size(0),), allowed_step, device=device, dtype=torch.long)
        with torch.cuda.amp.autocast(enabled=amp):
            f = model.features(images, bypass=bypass, allowed_steps=steps)
        features.append(f.float())
        labels.append(targets.to(device))
    return torch.cat(features), torch.cat(labels)


@torch.no_grad()
def evaluate_soft_routed(
    model: nn.Module,
    router,
    loader: DataLoader,
    device: torch.device,
    true_step: int,
    amp: bool = True,
    keep_only_step: Optional[int] = None,
) -> Tuple[float, int, float]:
    """Two-pass evaluation with SOFT step routing.

    Pass 1: bypass features -> step posterior [B, T] from the router.
    Pass 2: forward with each expert's gate scaled by the posterior mass of its
    introduction step (no renormalization — low confidence degrades gracefully
    toward the pure frozen path instead of committing to a wrong expert set).

    Returns:
        (accuracy, num_samples, fraction of samples whose posterior argmax is
        the true step — comparable to the hard-routing accuracy metric).
    """
    model.eval()
    correct, total, step_hits = 0, 0, 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=amp):
            bypass_features = model.features(images, bypass=True)
            posterior = router.step_posterior(bypass_features.float())  # [B, T]
            weights = posterior
            if keep_only_step is not None:
                # "newest-only" mode: experts fire only for samples the head
                # attributes to the newest step; every other sample takes the
                # pure frozen path, exactly matching its stored replay space.
                weights = torch.zeros_like(posterior)
                weights[:, keep_only_step] = posterior[:, keep_only_step]
            logits = model(images, soft_step_weights=weights)
        correct += (logits.argmax(dim=1) == targets).sum().item()
        step_hits += (posterior.argmax(dim=1) == true_step).sum().item()
        total += targets.size(0)
    assert total > 0
    return correct / total, total, step_hits / total


@torch.no_grad()
def evaluate_isolated(
    model: nn.Module,
    discriminator,
    loader: DataLoader,
    device: torch.device,
    true_step: int,
    amp: bool = True,
) -> Tuple[float, int, float]:
    """Two-pass evaluation with discriminator-gated experts (Track C).

    Pass 1: bypass features -> predicted step per sample.
    Pass 2: forward with only the predicted step's experts active
    (samples predicted as step 0 take the pure frozen path).

    Returns:
        (accuracy, num_samples, fraction of samples whose step was predicted
        correctly — the discriminator's own quality on this loader).
    """
    model.eval()
    correct, total, step_hits = 0, 0, 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=amp):
            bypass_features = model.features(images, bypass=True)
            predicted_steps = discriminator.predict(bypass_features.float())  # [B]
            logits = model(images, allowed_steps=predicted_steps)
        correct += (logits.argmax(dim=1) == targets).sum().item()
        step_hits += (predicted_steps == true_step).sum().item()
        total += targets.size(0)
    assert total > 0
    return correct / total, total, step_hits / total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp: bool = True,
) -> Tuple[float, int]:
    """Rank-1 accuracy over ``loader``.

    The model's head masks not-yet-seen classes to -1e4, so a plain argmax is
    already 'restricted to seen classes'.

    Returns:
        (accuracy in [0, 1], number of samples).
    """
    model.eval()
    correct, total = 0, 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=amp):
            logits = model(images)
        correct += (logits.argmax(dim=1) == targets).sum().item()
        total += targets.size(0)
    assert total > 0
    return correct / total, total


@torch.no_grad()
def evaluate_fecam_routed(
    model: nn.Module,
    router,
    loader: DataLoader,
    device: torch.device,
    true_step: int,
    routing: str,
    newest_step: int,
    fuse_weight: float = 0.0,
    fuse_tau: float = 1.0,
    amp: bool = True,
    restrict_to_step: bool = False,
    rescore_topk: int = 0,
    rescore_beta: float = 1.0,
) -> Tuple[float, int, float]:
    """Two-pass evaluation with a FecamStepRouter.

    Pass 1: bypass features -> FeCAM class scores -> step (hard) or step posterior.
    Pass 2: routed forward -> head logits. With fuse_weight > 0 the prediction is
    argmax[log_softmax(head) + w * log_softmax(fecam / tau)] (late fusion).
    """
    model.eval()
    correct, total, step_hits = 0, 0, 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=amp):
            bypass_features = model.features(images, bypass=True)
        scores = router.scores(bypass_features.float())  # [B, C], -inf inactive
        steps = router.class_to_step[scores.argmax(dim=1)]
        if rescore_topk > 0 and routing == "hard":
            # C: run the experts of the k most likely steps and keep the step whose
            # expert brings x closest to one of ITS OWN class keys (+ beta * bypass log-posterior).
            post = router.step_posterior(bypass_features.float()).clamp_min(1e-12)  # [B, T]
            top = post.topk(min(rescore_topk, post.size(1)), dim=1).indices  # [B, k]
            best_val = torch.full((images.size(0),), float("-inf"), device=images.device)
            best_step = steps.clone()
            for j in range(top.size(1)):
                s_j = top[:, j]
                with torch.cuda.amp.autocast(enabled=amp):
                    feats_j = model.features(images, allowed_steps=s_j)
                sc_j = router.scores(feats_j.float())
                own = router.class_to_step.unsqueeze(0) == s_j.unsqueeze(1)
                val = sc_j.masked_fill(~own, float("-inf")).max(dim=1).values
                val = val + rescore_beta * post.gather(1, s_j[:, None]).squeeze(1).log()
                better = val > best_val
                best_val = torch.where(better, val, best_val)
                best_step = torch.where(better, s_j, best_step)
            steps = best_step
        weights = None
        if routing != "hard":
            weights = router.step_posterior(bypass_features.float())
            if routing == "newest":
                keep = torch.zeros_like(weights)
                keep[:, newest_step] = weights[:, newest_step]
                weights = keep
        with torch.cuda.amp.autocast(enabled=amp):
            if routing == "hard":
                logits = model(images, allowed_steps=steps)
            else:
                logits = model(images, soft_step_weights=weights)
        z = logits.float()
        if fuse_weight > 0.0:
            z = torch.log_softmax(z, dim=1) + fuse_weight * torch.log_softmax(scores / fuse_tau, dim=1)
        if restrict_to_step and routing == "hard":
            outside = router.class_to_step.unsqueeze(0) != steps.unsqueeze(1)  # [B, C]
            z = z.masked_fill(outside, float("-inf"))
        correct += (z.argmax(dim=1) == targets).sum().item()
        step_hits += (steps == true_step).sum().item()
        total += targets.size(0)
    assert total > 0
    return correct / total, total, step_hits / total


@torch.no_grad()
def evaluate_stick_routed(
    model: nn.Module,
    router0,
    expert_routers: Dict,
    loader: DataLoader,
    device: torch.device,
    true_step: int,
    newest_step: int,
    tau: float,
    beta: float,
    fuse_weight: float = 0.0,
    fuse_tau: float = 1.0,
    amp: bool = True,
    mix_T: float = 0.0,
) -> Tuple[float, int, float]:
    """Stick-breaking task identity with Gaussian keys in every expert space.

    q_0 = p(step 0 | bypass keys over all seen classes); for s = 1..t-1, the step-s experts are switched on and
    q_s = p(step s | keys of classes in steps s..t, in expert-s space); p(s) = q_s * prod_{u<s} (1 - q_u).
    The chosen step is argmax_s log p(s) + beta * log p_bypass(s); its expert + head then predicts inside the
    step, optionally fused with the bypass keys.
    """
    model.eval()
    c2s = router0.class_to_step
    t = newest_step
    correct, total, hits = 0, 0, 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        B = images.size(0)
        with torch.cuda.amp.autocast(enabled=amp):
            f0 = model.features(images, bypass=True)
        sc0 = router0.scores(f0.float())  # [B, C] over seen classes
        p_cls = torch.softmax(sc0 / tau, dim=1)
        p0 = torch.zeros(B, t + 1, device=device).scatter_add_(1, c2s[: sc0.size(1)].unsqueeze(0).expand(B, -1)
                                                               .clamp_max(t), p_cls)
        lp = torch.zeros(B, t + 1, device=device)
        rest = torch.zeros(B, device=device)
        feats = {0: f0}
        for s in range(t + 1):
            if s == t:
                lp[:, s] = rest
                break
            if s == 0:
                sc = sc0
            else:
                with torch.cuda.amp.autocast(enabled=amp):
                    fs = model.features(images, allowed_steps=torch.full((B,), s, device=device, dtype=torch.long))
                feats[s] = fs
                sc = expert_routers[s].scores(fs.float())
            p = torch.softmax(sc / tau, dim=1)
            q = (p * (c2s == s).float().unsqueeze(0)).sum(1).clamp(1e-6, 1 - 1e-6)
            lp[:, s] = rest + q.log()
            rest = rest + (1 - q).log()
        comb = lp + beta * p0.clamp_min(1e-12).log()
        steps = comb.argmax(dim=1)
        if mix_T > 0.0:
            # PP2 (ProbPrompt moment-matched mixture, output-space form): every step's expert votes inside its
            # own classes, weighted by the stick posterior.
            with torch.cuda.amp.autocast(enabled=amp):
                feats[t] = model.features(images, allowed_steps=torch.full((B,), t, device=device, dtype=torch.long))
            post = torch.softmax(comb / mix_T, dim=1)  # [B, t+1]
            active = torch.isfinite(sc0[0])
            own = torch.zeros_like(sc0)
            for s in range(t + 1):
                m = (c2s == s) & active
                if not bool(m.any()):
                    continue
                zs = model.head(feats[s].float()).float()
                own[:, m] = torch.softmax(zs[:, m], dim=1)
            mix = post.gather(1, c2s.clamp_max(t).unsqueeze(0).expand(B, -1)) * own
            z = mix.clamp_min(1e-12).log().masked_fill(~active.unsqueeze(0), float("-inf"))
            if fuse_weight > 0.0:
                z = z + fuse_weight * torch.log_softmax(sc0 / tau, dim=1)
        else:
            with torch.cuda.amp.autocast(enabled=amp):
                logits = model(images, allowed_steps=steps)
            z = torch.log_softmax(logits.float(), dim=1)
            if fuse_weight > 0.0:
                z = z + fuse_weight * torch.log_softmax(sc0 / fuse_tau, dim=1)
            z = z.masked_fill(c2s.unsqueeze(0) != steps.unsqueeze(1), float("-inf"))
        correct += (z.argmax(dim=1) == targets).sum().item()
        hits += (steps == true_step).sum().item()
        total += B
    assert total > 0
    return correct / total, total, hits / total
