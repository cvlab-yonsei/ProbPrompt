"""v2 search space: per-step (e, r, site-mask, routing, snapshot, lr-branch).

Changes vs v1:
- ``dual_view`` removed (lost 10/10 steps, largest regret).
- ``epochs``/``expert_lr`` become ``ft_epochs``/``ft_lr`` — the candidate's
  REAL finetune procedure applied on top of the shared warm-start supernet.
- NEW ``mask``: which of the 10 sites carry this step's experts (2^10 subsets;
  free under weight sharing — masking is deactivation at eval).

Per-step distinct configs ~ 2.2e5 (vs 435 in v1) -> evolution is now essential.
"""

import random
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

# v2.1 (warm-start direct search): candidates FINETUNE from the shared
# supernet initialization with their own real procedure — evaluation dynamics
# equal deployment dynamics, so no rank-fidelity gate is needed.  (Pure
# inherited ranking failed G1 three times: procedure dims dominate and weight
# sharing changes training dynamics.)
FT_EPOCHS = (5, 10, 20)
FT_LRS = (5.0e-3, 5.0e-2)


def set_ft_epochs(values) -> None:
    """Override the finetune-budget axis (e.g. to double the training budget).

    Called once by the orchestrator from ``cfg.search.ft_epochs``; the space
    operators read these module globals at call time, so this is enough.
    """
    global FT_EPOCHS, STAGE1_PIN, STAGE2_GRID
    FT_EPOCHS = tuple(int(v) for v in values)
    assert len(FT_EPOCHS) == 3 and all(e > 0 for e in FT_EPOCHS)
    STAGE1_PIN = {"ft_epochs": FT_EPOCHS[0], "ft_lr": 5.0e-3}
    STAGE2_GRID = [
        (FT_EPOCHS[0], 5.0e-3), (FT_EPOCHS[0], 5.0e-2), (FT_EPOCHS[1], 5.0e-3)
    ]
ROUTINGS = ("hard", "soft", "newest")


def set_routings(values) -> None:
    """Restrict the routing axis (``cfg.search.routings``); e.g. "hard" for routers that ignore it (stick)."""
    global ROUTINGS
    ROUTINGS = tuple(v.strip() for v in values if v.strip())
    assert ROUTINGS and set(ROUTINGS) <= {"hard", "soft", "newest"}
RANKS = (2, 4, 8)
MAX_EXPERTS = 4

# Per-site params per (expert x unit rank): C_in*k*k + C_out.
# Order MUST match SITE_PRESETS["layer34"] (see models/molce_net.py).
SITE_PARAM_TABLE: Tuple[Tuple[str, int], ...] = (
    ("layer3.0.conv1", 128 * 9 + 256),
    ("layer3.0.conv2", 256 * 9 + 256),
    ("layer3.1.conv1", 256 * 9 + 256),
    ("layer3.1.conv2", 256 * 9 + 256),
    ("layer4.0.conv1", 256 * 9 + 512),
    ("layer4.0.conv2", 512 * 9 + 512),
    ("layer4.1.conv1", 512 * 9 + 512),
    ("layer4.1.conv2", 512 * 9 + 512),
    ("layer3.0.downsample.0", 128 * 1 + 256),
    ("layer4.0.downsample.0", 256 * 1 + 512),
)
NUM_SITES = len(SITE_PARAM_TABLE)


@dataclass(frozen=True)
class StepConfigV2:
    num_experts: int
    rank: int
    mask: Tuple[bool, ...]  # len NUM_SITES
    routing: str
    ft_epochs: int  # finetune epochs from the warm supernet init
    ft_lr: float  # finetune lr for the active bank prefix

    def canonical(self) -> "StepConfigV2":
        if self.routing not in ROUTINGS:  # restricted routing axis (set_routings)
            return StepConfigV2(self.num_experts, self.rank, self.mask, ROUTINGS[0], self.ft_epochs,
                                self.ft_lr).canonical()
        if self.num_experts == 0 or self.rank == 0 or not any(self.mask):
            return StepConfigV2(
                0, 0, tuple([False] * NUM_SITES), self.routing, self.ft_epochs, self.ft_lr
            )
        return self

    @property
    def has_experts(self) -> bool:
        return self.num_experts > 0

    def added_params(self) -> int:
        if not self.has_experts:
            return 0
        per_rank = sum(p for (_, p), on in zip(SITE_PARAM_TABLE, self.mask) if on)
        return self.num_experts * self.rank * per_rank

    def to_dict(self) -> Dict:
        payload = asdict(self)
        payload["mask"] = list(self.mask)
        return payload

    @classmethod
    def from_dict(cls, payload: Dict) -> "StepConfigV2":
        payload = dict(payload)
        payload["mask"] = tuple(bool(b) for b in payload["mask"])
        return cls(**payload).canonical()


def random_config_v2(rng: random.Random) -> StepConfigV2:
    mask = tuple(rng.random() < 0.7 for _ in range(NUM_SITES))
    return StepConfigV2(
        num_experts=rng.choice(range(MAX_EXPERTS + 1)),
        rank=rng.choice(RANKS),
        mask=mask,
        routing=rng.choice(ROUTINGS),
        ft_epochs=rng.choice(FT_EPOCHS),
        ft_lr=rng.choice(FT_LRS),
    ).canonical()


def mutate_v2(config: StepConfigV2, rng: random.Random) -> StepConfigV2:
    payload = config.to_dict()
    dim = rng.choice(["num_experts", "rank", "mask", "ft_epochs", "ft_lr"] + (["routing"] if len(ROUTINGS) > 1 else []))
    if dim == "mask":
        mask = list(payload["mask"])
        for _ in range(rng.choice((1, 2))):  # flip 1-2 bits
            i = rng.randrange(NUM_SITES)
            mask[i] = not mask[i]
        payload["mask"] = mask
    else:
        choices = {
            "num_experts": range(MAX_EXPERTS + 1),
            "rank": RANKS,
            "routing": ROUTINGS,
            "ft_epochs": FT_EPOCHS,
            "ft_lr": FT_LRS,
        }[dim]
        payload[dim] = rng.choice([v for v in choices if v != payload[dim]])
    return StepConfigV2.from_dict(payload)


def crossover_v2(a: StepConfigV2, b: StepConfigV2, rng: random.Random) -> StepConfigV2:
    pa, pb = a.to_dict(), b.to_dict()
    child = {
        k: (pa[k] if rng.random() < 0.5 else pb[k])
        for k in ("num_experts", "rank", "routing", "ft_epochs", "ft_lr")
    }
    child["mask"] = [
        (ma if rng.random() < 0.5 else mb) for ma, mb in zip(pa["mask"], pb["mask"])
    ]
    return StepConfigV2.from_dict(child)


# ---- v2.2 stage-1 ops: architecture+routing subspace only ------------------
# Stage-1 (head-only calibrated) evaluation cannot rank procedure dims, so the
# evolution explores (e, r, mask, routing) with the procedure pinned; stage-2
# expands the finalists over a small procedure grid with real finetuning.
STAGE1_PIN = {"ft_epochs": 5, "ft_lr": 5.0e-3}
STAGE2_GRID = [(5, 5.0e-3), (5, 5.0e-2), (10, 5.0e-3)]  # v2.1 winner prior


def _pin(config: StepConfigV2) -> StepConfigV2:
    payload = config.to_dict()
    payload.update(STAGE1_PIN)
    return StepConfigV2.from_dict(payload)


def random_config_arch(rng: random.Random) -> StepConfigV2:
    return _pin(random_config_v2(rng))


def mutate_arch(config: StepConfigV2, rng: random.Random) -> StepConfigV2:
    payload = config.to_dict()
    dim = rng.choice(["num_experts", "rank", "mask"] + (["routing"] if len(ROUTINGS) > 1 else []))
    if dim == "mask":
        mask = list(payload["mask"])
        for _ in range(rng.choice((1, 2))):
            i = rng.randrange(NUM_SITES)
            mask[i] = not mask[i]
        payload["mask"] = mask
    else:
        choices = {
            "num_experts": range(MAX_EXPERTS + 1),
            "rank": RANKS,
            "routing": ROUTINGS,
        }[dim]
        payload[dim] = rng.choice([v for v in choices if v != payload[dim]])
    return _pin(StepConfigV2.from_dict(payload))


def crossover_arch(a: StepConfigV2, b: StepConfigV2, rng: random.Random) -> StepConfigV2:
    return _pin(crossover_v2(a, b, rng))


def expand_procedures(config: StepConfigV2) -> List[StepConfigV2]:
    """Stage-2: a finalist architecture crossed with the procedure grid."""
    out = []
    for ft_epochs, ft_lr in STAGE2_GRID:
        payload = config.to_dict()
        payload.update({"ft_epochs": ft_epochs, "ft_lr": ft_lr})
        out.append(StepConfigV2.from_dict(payload))
    return out


def anchor_configs_v2(v1_winner: Dict = None) -> List[StepConfigV2]:
    """Anchors: full-mask E5a form, no-expert form, and (if given) the v1
    winner of this step mapped into v2.1 coordinates (scratch epochs halved:
    warm start reaches comparable states in roughly half the epochs)."""
    full = tuple([True] * NUM_SITES)
    anchors = [
        StepConfigV2(2, 8, full, "hard", 10, 5.0e-2),
        StepConfigV2(0, 0, tuple([False] * NUM_SITES), "soft", 10, 5.0e-3).canonical(),
    ]
    if v1_winner:
        anchors.append(
            StepConfigV2(
                num_experts=v1_winner["num_experts"],
                rank=max(v1_winner["rank"], 2) if v1_winner["num_experts"] else 0,
                mask=full if v1_winner["num_experts"] else tuple([False] * NUM_SITES),
                routing=v1_winner["routing"],
                ft_epochs=min(FT_EPOCHS, key=lambda s: abs(s - v1_winner["epochs"] // 2)),
                ft_lr=min(FT_LRS, key=lambda l: abs(l - v1_winner["expert_lr"])),
            ).canonical()
        )
    return anchors
