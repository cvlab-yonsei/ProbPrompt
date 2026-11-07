"""Search space v1: per-step configuration.

Six dimensions per incremental step — two architectural (num_experts, rank)
and four procedural (routing, dual_view, expert_lr, epochs).  Raw product is
720; configs with num_experts==0 or rank==0 collapse to a canonical
"no-expert" form (only epochs matters), giving 435 distinct configs.
"""

import random
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

SPACE: Dict[str, Tuple] = {
    "num_experts": (0, 1, 2, 3, 4),
    "rank": (0, 2, 4, 8),
    "routing": ("hard", "soft", "newest"),
    "dual_view": (False, True),
    "expert_lr": (5.0e-3, 5.0e-2),
    "epochs": (10, 20, 40),
}

# Per-expert parameter count per unit rank over the layer34 site preset
# (sum of C_in*k*k + C_out over the 10 sites); router adds 2*C_in per expert
# per site plus one bias.  Verified against measured extra_params.
_PER_EXPERT_PER_RANK = 28_416
_ROUTER_PER_EXPERT = 2 * 3_072 + 10


@dataclass(frozen=True)
class StepConfig:
    num_experts: int
    rank: int
    routing: str  # {"hard", "soft", "newest"} — eval-time routing policy
    dual_view: bool
    expert_lr: float
    epochs: int

    def canonical(self) -> "StepConfig":
        """Collapse degenerate no-expert configs to one canonical form."""
        if self.num_experts == 0 or self.rank == 0:
            return StepConfig(0, 0, "hard", False, SPACE["expert_lr"][1], self.epochs)
        return self

    @property
    def has_experts(self) -> bool:
        return self.num_experts > 0 and self.rank > 0

    def added_params(self) -> int:
        """Parameters this step's config adds (experts + router columns)."""
        if not self.has_experts:
            return 0
        return self.num_experts * (self.rank * _PER_EXPERT_PER_RANK + _ROUTER_PER_EXPERT)

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict) -> "StepConfig":
        return cls(**payload).canonical()


def random_config(rng: random.Random) -> StepConfig:
    return StepConfig(**{k: rng.choice(v) for k, v in SPACE.items()}).canonical()


def mutate(config: StepConfig, rng: random.Random) -> StepConfig:
    """Change one randomly chosen dimension to a different value."""
    payload = config.to_dict()
    dim = rng.choice(list(SPACE.keys()))
    choices = [v for v in SPACE[dim] if v != payload[dim]]
    payload[dim] = rng.choice(choices)
    return StepConfig(**payload).canonical()


def crossover(a: StepConfig, b: StepConfig, rng: random.Random) -> StepConfig:
    pa, pb = a.to_dict(), b.to_dict()
    child = {k: (pa[k] if rng.random() < 0.5 else pb[k]) for k in SPACE}
    return StepConfig(**child).canonical()


def anchor_configs() -> List[StepConfig]:
    """Known-good starting points seeded into every step's population."""
    return [
        # E5a(현 최고 고정 구성): 2 experts, rank 8, hard routing
        StepConfig(2, 8, "hard", False, 5.0e-2, 20),
        # E5b(리플레이-only): no experts
        StepConfig(0, 0, "hard", False, 5.0e-2, 20).canonical(),
        # E6f(dual-view) 계열
        StepConfig(2, 8, "newest", True, 5.0e-2, 20),
    ]
