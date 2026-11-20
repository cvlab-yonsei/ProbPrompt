"""Step discriminator for expert isolation (Track C, decision DR-2).

One tiny autoencoder per incremental step, each trained ONLY on that step's
backbone (expert-bypass) GAP features with MSE reconstruction loss — so the
whole construct stays replay-free.  At inference the step with the smallest
reconstruction error claims the sample, and only that step's experts are
activated (samples claimed by step 0 take the pure frozen path).

This is MoE-Adapters' DDAS reduced to its replay-free core: no zero-shot
fallback, hence no threshold hyperparameter — always argmin.
"""

from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


class _StepAutoencoder(nn.Module):
    def __init__(self, feature_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Linear(feature_dim, hidden_dim)
        self.decoder = nn.Linear(hidden_dim, feature_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """features [B, D] -> reconstruction [B, D]."""
        return self.decoder(torch.relu(self.encoder(features)))


class StepDiscriminator(nn.Module):
    """Bank of per-step autoencoders + argmin-error step prediction."""

    def __init__(self, feature_dim: int = 512, hidden_dim: int = 64) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.autoencoders = nn.ModuleList()

    @property
    def num_steps(self) -> int:
        return len(self.autoencoders)

    def fit_step(
        self,
        features: torch.Tensor,
        epochs: int = 30,
        lr: float = 1.0e-3,
        batch_size: int = 512,
    ) -> float:
        """Train a fresh autoencoder on one step's features [N, D]; returns final MSE.

        Features should be pre-normalized only by whatever the backbone does —
        we deliberately fit raw GAP features so scale carries information.
        """
        assert features.dim() == 2 and features.size(1) == self.feature_dim
        device = features.device
        ae = _StepAutoencoder(self.feature_dim, self.hidden_dim).to(device)
        optimizer = torch.optim.Adam(ae.parameters(), lr=lr, weight_decay=1.0e-4)
        final = 0.0
        for _ in range(epochs):
            perm = torch.randperm(features.size(0), device=device)
            for start in range(0, features.size(0), batch_size):
                batch = features[perm[start : start + batch_size]]
                loss = torch.nn.functional.mse_loss(ae(batch), batch)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                final = loss.item()
        ae.eval()
        for p in ae.parameters():
            p.requires_grad = False
        self.autoencoders.append(ae)
        return final

    @torch.no_grad()
    def errors(self, features: torch.Tensor) -> torch.Tensor:
        """features [B, D] -> per-step reconstruction errors [B, T]."""
        assert self.num_steps > 0, "no fitted steps"
        errs = [
            ((ae(features) - features) ** 2).mean(dim=1) for ae in self.autoencoders
        ]
        return torch.stack(errs, dim=1)

    @torch.no_grad()
    def predict(self, features: torch.Tensor) -> torch.Tensor:
        """features [B, D] -> predicted step ids [B]."""
        return self.errors(features).argmin(dim=1)


class HeadStepRouter:
    """Step prediction via the trained cosine head itself (isolation="head").

    bypass feature -> head logits (masked to active classes) -> argmax class
    -> that class's introduction step.  Strictly stronger than raw-cosine NCM
    whenever the head is better calibrated than unnormalized class means, and
    class confusions *within* the same step still route correctly.
    """

    def __init__(self, head, class_to_step: torch.Tensor) -> None:
        self.head = head
        self.class_to_step = class_to_step  # [num_classes] long

    @torch.no_grad()
    def predict(self, features: torch.Tensor) -> torch.Tensor:
        """features [B, D] -> predicted step ids [B]."""
        logits = self.head(features.float())  # [B, num_classes], inactive masked
        return self.class_to_step.to(features.device)[logits.argmax(dim=1)]

    @torch.no_grad()
    def step_posterior(self, features: torch.Tensor) -> torch.Tensor:
        """features [B, D] -> step posterior [B, T].

        Softmax over active-class logits, then class probabilities summed per
        introduction step: p(step t | x) = sum_{c in step t} p(c | x).
        """
        logits = self.head(features.float())  # [B, num_classes]
        probs = torch.softmax(logits, dim=1)  # inactive classes ~0 (masked -1e4)
        num_steps = int(self.class_to_step.max()) + 1
        posterior = torch.zeros(features.size(0), num_steps, device=features.device)
        posterior.scatter_add_(
            1,
            self.class_to_step.to(features.device).unsqueeze(0).expand(features.size(0), -1),
            probs,
        )
        return posterior


class PrototypeStepRouter:
    """Step prediction via nearest stored class mean (isolation="prototype").

    Uses the ClassFeatureStore that feature replay maintains anyway (DR-1), so
    it costs nothing extra: bypass feature -> nearest class prototype (cosine)
    -> that class's introduction step.  Empirically far more accurate than the
    per-step autoencoder, whose accuracy collapses as steps accumulate.
    """

    def __init__(self, store, class_to_step: torch.Tensor) -> None:
        self.store = store
        self.class_to_step = class_to_step  # [num_classes] long

    @torch.no_grad()
    def predict(self, features: torch.Tensor) -> torch.Tensor:
        """features [B, D] -> predicted step ids [B]."""
        classes = self.store.stored_classes()
        assert classes, "no stored prototypes"
        means = self.store.mean[classes]  # [C_seen, D]
        f = torch.nn.functional.normalize(features.float(), dim=1)
        m = torch.nn.functional.normalize(means, dim=1)
        nearest = (f @ m.T).argmax(dim=1)  # [B] index into `classes`
        class_ids = torch.as_tensor(classes, device=features.device)[nearest]
        return self.class_to_step.to(features.device)[class_ids]


class FecamStepRouter:
    """Step routing and class scores from the stored Gaussian class statistics.

    FeCAM-style (Goswami et al., NeurIPS'23) Bayes classifier in the SAME space
    the statistics live in (expert-bypass, optionally Tukey-transformed):
    stored covariance -> undo the store's diagonal shrinkage -> FeCAM shrinkage
    (cov + a1*V1*I + a2*V2*(1-I)) -> correlation normalization -> Mahalanobis.
    Unlike HeadStepRouter it does not depend on head rows that were fitted on
    expert-path features, which is what made newest-step routing fail
    .
    """

    def __init__(self, store, class_to_step: torch.Tensor, active_classes, a1: float, a2: float,
                 posterior_tau: float = 1.0) -> None:
        # posterior_tau: Tukey-space Mahalanobis distances are O(1), so softmax(-d) at tau=1 is nearly
        # uniform (posterior temperature bug); ~0.01 gives a calibrated posterior.
        self.posterior_tau = posterior_tau
        active = torch.as_tensor(sorted(active_classes), dtype=torch.long)
        assert bool(store.filled[active].all()), "router needs statistics for every active class"
        device = store.mean.device
        cov = store.cov[active].double()
        dim = cov.shape[-1]
        eye = torch.eye(dim, dtype=cov.dtype, device=device)
        diag = cov * eye
        cov = diag + (cov - diag) / (1.0 - store.shrinkage)  # exact inverse of the store's shrinkage
        v1 = torch.diagonal(cov, dim1=-2, dim2=-1).mean(-1)[:, None, None]
        v2 = ((cov * (1 - eye)).sum((-2, -1)) / (dim * dim - dim))[:, None, None]
        cov = cov + a1 * v1 * eye + a2 * v2 * (1 - eye)
        sd = torch.diagonal(cov, dim1=-2, dim2=-1).sqrt()
        cov = cov / (sd[:, :, None] * sd[:, None, :])
        self.precision = torch.stack(
            [torch.cholesky_inverse(torch.linalg.cholesky(c)) for c in cov]
        ).float()  # [C_active, D, D]
        self.mean = store.mean[active].float()  # [C_active, D]
        self.active = active.to(device)
        self.num_classes = store.mean.shape[0]
        self.class_to_step = class_to_step.to(device)
        self.num_steps = int(class_to_step.max()) + 1
        self.store = store

    @torch.no_grad()
    def scores(self, features: torch.Tensor) -> torch.Tensor:
        """bypass features [B, D] (raw) -> class scores [B, num_classes]; -inf for inactive."""
        with torch.autocast(device_type=features.device.type, enabled=False):  # fp32 Mahalanobis
            f = self.store._forward_transform(features.float())
            diff = f[:, None, :] - self.mean[None]  # [B, C, D]
            dist = torch.einsum("bcd,cde,bce->bc", diff, self.precision, diff).float()
        out = torch.full((f.shape[0], self.num_classes), float("-inf"), device=f.device)
        out[:, self.active] = -dist
        return out

    @torch.no_grad()
    def predict(self, features: torch.Tensor) -> torch.Tensor:
        return self.class_to_step[self.scores(features).argmax(dim=1)]

    @torch.no_grad()
    def step_posterior(self, features: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(self.scores(features) / self.posterior_tau, dim=1)
        posterior = torch.zeros(features.size(0), self.num_steps, device=features.device)
        posterior.scatter_add_(1, self.class_to_step.unsqueeze(0).expand(features.size(0), -1), probs)
        return posterior


class GaussianReplayRouter(FecamStepRouter):
    """PP4b (ProbPrompt-style probabilistic classifier; = SLCA-style classifier alignment).

    A linear classifier over the bypass (Tukey) space trained ONLY on samples drawn from the stored
    per-class Gaussians, balanced over every active class (no real features, so no old/new bias).
    Same interface as FecamStepRouter: scores() are class logits (-inf inactive), posterior_tau = 1.
    frozen-backbone A_avg 81.0-81.3 vs FeCAM 77.2.
    """

    def __init__(self, store, class_to_step: torch.Tensor, active_classes, state: Dict) -> None:  # noqa: D107
        self.posterior_tau = 1.0
        device = store.mean.device
        self.active = torch.as_tensor(sorted(active_classes), dtype=torch.long, device=device)
        self.num_classes = store.mean.shape[0]
        self.class_to_step = class_to_step.to(device)
        self.num_steps = int(class_to_step.max()) + 1
        self.store = store
        self.weight = state["weight"].to(device).float()
        self.bias = state["bias"].to(device).float()
        self.center = state["center"].to(device).float()
        self.scale = float(state["scale"])
        assert torch.equal(state["active"].to(device), self.active), "PP4b trained on another class set"

    @staticmethod
    def train_state(store, active_classes, seed: int, epochs: int = 30, samples: int = 500,
                    lr: float = 0.1, weight_decay: float = 5e-4, batch: int = 512) -> Dict:
        active = torch.as_tensor(sorted(active_classes), dtype=torch.long)
        assert bool(store.filled[active].all())
        device = store.mean.device
        gen = torch.Generator(device=device).manual_seed(seed)
        torch.manual_seed(seed)
        mean = store.mean[active].float()
        dim = mean.shape[1]
        chols = []
        for c in active.tolist():
            cov = store.cov[c].double()
            cov = cov + 1e-4 * cov.diagonal().mean() * torch.eye(dim, device=device, dtype=cov.dtype)
            chols.append(torch.linalg.cholesky(cov).float())
        center, scale = mean.mean(0), float(mean.std(0).mean())
        net = nn.Linear(dim, len(active)).to(device)
        opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        labels = torch.arange(len(active), device=device).repeat_interleave(samples)
        with torch.enable_grad(), torch.autocast(device_type=device.type, enabled=False):
            for _ in range(epochs):
                x = torch.cat([mean[i] + torch.randn(samples, dim, device=device, generator=gen) @ chols[i].T
                               for i in range(len(active))])
                perm = torch.randperm(len(labels), device=device, generator=gen)
                for i in range(0, len(labels), batch):
                    b = perm[i:i + batch]
                    loss = F.cross_entropy(net((x[b] - center) / scale), labels[b])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                sched.step()
        weight = torch.zeros(store.mean.shape[0], dim, device=device)
        bias = torch.zeros(store.mean.shape[0], device=device)
        weight[active.to(device)] = net.weight.detach()
        bias[active.to(device)] = net.bias.detach()
        return {"weight": weight.cpu(), "bias": bias.cpu(), "center": center.cpu(), "scale": scale,
                "active": active}

    @torch.no_grad()
    def scores(self, features: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=features.device.type, enabled=False):
            f = (self.store._forward_transform(features.float()) - self.center) / self.scale
            z = f @ self.weight.T + self.bias
        out = torch.full_like(z, float("-inf"))
        out[:, self.active] = z[:, self.active]
        return out


class ExpertKeyStore:
    """Class Gaussians in each step-expert's feature space.

    Space s (step-s experts switched on) can only hold classes whose images arrive at or after step s, so
    space s answers p(step = s | step >= s, x).  Entries {(space, class): (mean fp32, cov fp16)} on CPU; the
    covariance gets the same diagonal shrinkage and transform as the main ClassFeatureStore.
    """

    def __init__(self, num_classes: int, dim: int, shrinkage: float, transform: str, tukey_lambda: float) -> None:
        self.num_classes, self.dim = num_classes, dim
        self.shrinkage, self.transform, self.tukey_lambda = shrinkage, transform, tukey_lambda
        self.entries: Dict = {}

    def _forward_transform(self, features: torch.Tensor) -> torch.Tensor:
        if self.transform == "tukey":
            return features.clamp_min(0.0).pow(self.tukey_lambda)
        return features

    @torch.no_grad()
    def update(self, space: int, class_id: int, features: torch.Tensor) -> None:
        f = self._forward_transform(features.float())
        mean = f.mean(0)
        cov = (f - mean).T @ (f - mean) / (f.size(0) - 1)
        cov = (1.0 - self.shrinkage) * cov + self.shrinkage * torch.diag(cov.diag())
        self.entries[(int(space), int(class_id))] = (mean.cpu(), cov.half().cpu())

    def state_dict(self) -> Dict:
        return {"entries": self.entries, "meta": (self.shrinkage, self.transform, self.tukey_lambda)}

    def load_state_dict(self, state: Dict) -> None:
        self.entries = dict(state["entries"])

    def router(self, space: int, classes, class_to_step: torch.Tensor, a1: float, a2: float,
               device: torch.device) -> FecamStepRouter:
        """FeCAM router over ``classes`` in ``space`` (same math as the bypass router)."""
        from types import SimpleNamespace

        mean = torch.zeros(self.num_classes, self.dim, device=device)
        cov = torch.zeros(self.num_classes, self.dim, self.dim, device=device)
        filled = torch.zeros(self.num_classes, dtype=torch.bool, device=device)
        for c in classes:
            m, cv = self.entries[(int(space), int(c))]
            mean[c], cov[c], filled[c] = m.to(device), cv.float().to(device), True
        view = SimpleNamespace(mean=mean, cov=cov, filled=filled, shrinkage=self.shrinkage,
                               _forward_transform=self._forward_transform)
        return FecamStepRouter(view, class_to_step, classes, a1, a2)
