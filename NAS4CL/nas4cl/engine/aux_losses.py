"""Training-time components of the TAS-LoRA / ProbPrompt study. All default off.

- KeyMatchingLoss (C): ProbPrompt's Gaussian keys (here: the stored class Gaussians, FeCAM-shrunk) score the
  expert-path GAP features of the current step's images with -Mahalanobis; cross-entropy over all seen classes
  pulls each new image toward its own class key and away from every old key.  Keys are fixed statistics, so
  what is trained is the LoCon expert (and nothing else).
- maybe_enable_pp3 / PP4aRegularizer (PP3 / PP4a): probabilistic LoCon up-projection and the KL distribution
  regularization between successive iterations (ProbPrompt Eq.8-10, 12-14).
"""
from typing import Dict, List

import torch
import torch.nn.functional as F


class KeyMatchingLoss:
    def __init__(self, cfg, store, benchmark, step: int) -> None:
        from nas4cl.models.step_discriminator import FecamStepRouter

        c2s = torch.zeros(benchmark.num_classes, dtype=torch.long)
        for t in range(benchmark.num_steps):
            c2s[benchmark.classes_in_step(t)] = t
        seen = benchmark.classes_seen_until(step)
        router = FecamStepRouter(store, c2s, seen, cfg.molce.fecam_a1, cfg.molce.fecam_a2)
        self.mean, self.precision = router.mean, router.precision  # [C_seen, D], [C_seen, D, D]
        self.store = store
        self.tau = cfg.molce.key_loss_tau
        self.lut = torch.full((benchmark.num_classes,), -1, dtype=torch.long, device=store.mean.device)
        self.lut[router.active] = torch.arange(len(router.active), device=store.mean.device)

    def __call__(self, features: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=features.device.type, enabled=False):
            f = features.float()
            if self.store.transform == "tukey":
                # exact forward x^lam (same space as the stored keys); the backward factor lam*x^(lam-1) is
                # capped at x=1e-2 — near-zero GAP entries otherwise send ~1e4x gradients into the expert.
                lam = self.store.tukey_lambda
                xs = f.clamp_min(0.0)
                slope = lam * xs.detach().clamp_min(1e-2).pow(lam - 1.0)
                f = xs.detach().pow(lam) + (xs - xs.detach()) * slope
            diff = f[:, None, :] - self.mean[None]
            dist = torch.einsum("bcd,cde,bce->bc", diff, self.precision, diff)
            labels = self.lut[targets]
            assert bool((labels >= 0).all())
            return F.cross_entropy(-dist / self.tau, labels)


def maybe_enable_pp3(model, cfg) -> None:
    if cfg.molce.pp3_samples <= 0:
        return
    for site in model.site_list():
        if site.elastic_bank is not None:
            for expert in site.elastic_bank:
                if expert.up_logsigma is None:
                    expert.enable_pp3(cfg.molce.pp3_samples, cfg.molce.pp3_init_logsigma)


class PP4aRegularizer:
    """KL( N(mu_prev, sigma_prev^2) || N(mu, sigma^2) ) summed per expert, averaged over experts (Eq.13-14)."""

    def __init__(self, model) -> None:
        self.experts = [e for site in model.site_list() if site.elastic_bank is not None
                        for e in site.elastic_bank if e.up_logsigma is not None]
        self.cache: List = []
        self.update()

    @torch.no_grad()
    def update(self) -> None:
        self.cache = [(e.up_weight.detach().clone(), e.logsigma().detach().clone()) for e in self.experts]

    def loss(self) -> torch.Tensor:
        terms = []
        for e, (mu0, ls0) in zip(self.experts, self.cache):
            ls = e.logsigma()
            kl = ls - ls0 + ((2 * ls0).exp() + (mu0 - e.up_weight) ** 2) / (2 * (2 * ls).exp()) - 0.5
            terms.append(kl.sum())
        return torch.stack(terms).mean() if terms else torch.zeros(())
