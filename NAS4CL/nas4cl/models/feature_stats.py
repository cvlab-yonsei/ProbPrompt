"""Per-class feature statistics store for feature-space replay (Track B).

Stores, for each seen class, the mean and (shrinkage-regularized) covariance
of its backbone GAP features, and samples pseudo-features from the fitted
Gaussian.  Storing statistics — never images — keeps the method replay-free in
the sense fixed by decision DR-1.

The reference feature space is the expert-bypass (frozen base backbone) path,
so statistics computed once at a step remain valid for the whole run.
"""

from typing import Dict, List, Sequence

import torch
import torch.nn as nn


class ClassFeatureStore(nn.Module):
    """mean [C, D] + covariance [C, D, D] per class, with Gaussian sampling.

    ``transform="tukey"`` (P1): density estimation happens in
    the Tukey-transformed space t(x) = x^lambda where post-ReLU GAP features
    are far closer to Gaussian; samples are mapped back to raw space via the
    inverse s^(1/lambda).  The head/eval pipeline stays in raw space — only
    the quality of the replay distribution changes.
    """

    def __init__(
        self,
        num_classes: int,
        feature_dim: int,
        shrinkage: float = 0.25,
        transform: str = "none",
        tukey_lambda: float = 0.5,
    ) -> None:
        super().__init__()
        assert 0.0 <= shrinkage <= 1.0
        assert transform in ("none", "tukey")
        assert 0.0 < tukey_lambda <= 1.0
        self.shrinkage = shrinkage
        self.transform = transform
        self.tukey_lambda = tukey_lambda
        self.register_buffer("mean", torch.zeros(num_classes, feature_dim))
        self.register_buffer("cov", torch.zeros(num_classes, feature_dim, feature_dim))
        self.register_buffer("filled", torch.zeros(num_classes, dtype=torch.bool))
        self._chol_cache: Dict[int, torch.Tensor] = {}

    def _forward_transform(self, features: torch.Tensor) -> torch.Tensor:
        if self.transform == "tukey":
            return features.clamp_min(0.0).pow(self.tukey_lambda)
        return features

    def _inverse_transform(self, samples: torch.Tensor) -> torch.Tensor:
        if self.transform == "tukey":
            return samples.clamp_min(0.0).pow(1.0 / self.tukey_lambda)
        return samples

    @torch.no_grad()
    def update(self, class_id: int, features: torch.Tensor) -> None:
        """features [N, D] (N > 1, RAW space) -> store transformed-space stats."""
        assert features.dim() == 2 and features.size(0) > 1
        features = self._forward_transform(features.float())
        mean = features.mean(dim=0)
        centered = features - mean
        cov = centered.T @ centered / (features.size(0) - 1)  # [D, D]
        # Shrinkage toward the diagonal keeps the matrix well-conditioned when
        # N is small relative to D (5-class steps: ~1200 samples vs D=512).
        cov = (1.0 - self.shrinkage) * cov + self.shrinkage * torch.diag(cov.diag())
        self.mean[class_id] = mean
        self.cov[class_id] = cov
        self.filled[class_id] = True
        self._chol_cache.pop(class_id, None)

    def _chol(self, class_id: int) -> torch.Tensor:
        if class_id not in self._chol_cache:
            cov = self.cov[class_id]
            eye = torch.eye(cov.size(0), device=cov.device)
            self._chol_cache[class_id] = torch.linalg.cholesky(cov + 1.0e-5 * eye)
        return self._chol_cache[class_id]

    @torch.no_grad()
    def sample(self, class_id: int, num: int) -> torch.Tensor:
        """Draw ``num`` pseudo-features [num, D], returned in RAW space."""
        assert bool(self.filled[class_id]), f"class {class_id} has no statistics"
        chol = self._chol(class_id)  # [D, D]
        noise = torch.randn(num, chol.size(0), device=chol.device)
        return self._inverse_transform(self.mean[class_id] + noise @ chol.T)

    @torch.no_grad()
    def sample_classes(self, classes: Sequence[int], total: int) -> tuple:
        """Sample ``total`` features balanced over ``classes``.

        Returns:
            (features [total, D], labels [total])
        """
        classes = [c for c in classes if bool(self.filled[c])]
        assert classes, "no stored classes to replay"
        per_class = [total // len(classes)] * len(classes)
        for i in range(total - sum(per_class)):
            per_class[i] += 1
        feats: List[torch.Tensor] = []
        labels: List[torch.Tensor] = []
        for c, n in zip(classes, per_class):
            if n == 0:
                continue
            feats.append(self.sample(c, n))
            labels.append(torch.full((n,), c, dtype=torch.long, device=self.mean.device))
        return torch.cat(feats), torch.cat(labels)

    def stored_classes(self) -> List[int]:
        return torch.nonzero(self.filled, as_tuple=False).flatten().tolist()

    @torch.no_grad()
    def apply_drift(
        self,
        old_features: torch.Tensor,
        new_features: torch.Tensor,
        sigma_scale: float = 1.0,
    ) -> None:
        """Semantic Drift Compensation (Yu et al. 2020).

        ``old/new_features`` [N, D] are the SAME current-step samples embedded
        before/after the backbone adapted.  Each stored class mean is shifted
        by the drift of its feature-space neighborhood — no old images needed.
        Covariances are left untouched (standard SDC simplification).
        """
        assert old_features.shape == new_features.shape
        fo = self._forward_transform(old_features.float().to(self.mean.device))
        fn = self._forward_transform(new_features.float().to(self.mean.device))
        delta = fn - fo  # [N, D]
        # Neighborhood width = GLOBAL scatter of the current samples (a
        # per-class width would flatten the weighting and drag far-away
        # classes along with the average drift).
        sigma2 = (
            ((fo - fo.mean(dim=0)) ** 2).sum(dim=1).mean() * sigma_scale**2
        ).clamp_min(1.0e-8)
        for c in self.stored_classes():
            dist2 = ((fo - self.mean[c]) ** 2).sum(dim=1)  # [N]
            weights = torch.exp(-dist2 / (2.0 * sigma2))  # [N]
            if float(weights.sum()) < 1.0e-6:
                continue
            self.mean[c] += (weights.unsqueeze(1) * delta).sum(dim=0) / weights.sum()
            self._chol_cache.pop(c, None)


def make_store(cfg, device) -> "ClassFeatureStore":
    """Single construction point so every pipeline honors the replay config."""
    return ClassFeatureStore(
        cfg.cil.num_classes,
        512,
        shrinkage=cfg.cil.cov_shrinkage,
        transform=cfg.cil.replay_transform,
        tukey_lambda=cfg.cil.tukey_lambda,
    ).to(device)
