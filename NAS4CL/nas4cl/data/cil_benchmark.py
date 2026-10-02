"""Class-incremental split logic: class order, per-step class lists, subsets.

Labels are **never remapped**: the global 0..99 label space is kept and the
head/loss handle class subsets explicitly (masking).  The resolved split is
JSON-serializable for reproducibility (``to_json``/``from_json``).
"""

from typing import Dict, List, Optional, Sequence

import torch
from torch.utils.data import Dataset, Subset


class CILBenchmark:
    """50 + 5x10 (by default) class-incremental protocol over 100 classes."""

    def __init__(
        self,
        num_classes: int = 100,
        num_base: int = 50,
        num_inc: int = 5,
        seed: int = 0,
        class_order: Optional[Sequence[int]] = None,
    ) -> None:
        assert (num_classes - num_base) % num_inc == 0, (
            f"({num_classes}-{num_base}) must be divisible by {num_inc}"
        )
        self.num_classes = num_classes
        self.seed = seed
        if class_order is None:
            generator = torch.Generator().manual_seed(seed)
            class_order = torch.randperm(num_classes, generator=generator).tolist()
        self.class_order: List[int] = list(class_order)
        assert sorted(self.class_order) == list(range(num_classes)), "class_order must be a permutation"

        sizes = [num_base] + [num_inc] * ((num_classes - num_base) // num_inc)
        self.step_classes: List[List[int]] = []
        cursor = 0
        for size in sizes:
            self.step_classes.append(self.class_order[cursor : cursor + size])
            cursor += size

    @property
    def num_steps(self) -> int:
        return len(self.step_classes)

    def classes_in_step(self, step: int) -> List[int]:
        return list(self.step_classes[step])

    def classes_seen_until(self, step: int) -> List[int]:
        """All classes in steps 0..step (inclusive), in encounter order."""
        seen: List[int] = []
        for s in range(step + 1):
            seen += self.step_classes[s]
        return seen

    def step_subset(self, dataset: Dataset, step: int) -> Subset:
        """Subset of ``dataset`` whose targets belong to step's classes.

        Uses only ``dataset.targets`` (never loads images).
        """
        wanted = set(self.step_classes[step])
        targets: Sequence[int] = dataset.targets  # type: ignore[attr-defined]
        indices = [i for i, t in enumerate(targets) if t in wanted]
        assert indices, f"step {step} matched no samples"
        return Subset(dataset, indices)

    def to_json(self) -> Dict:
        return {
            "num_classes": self.num_classes,
            "seed": self.seed,
            "class_order": self.class_order,
            "step_classes": self.step_classes,
        }

    @classmethod
    def from_json(cls, payload: Dict) -> "CILBenchmark":
        bench = cls(
            num_classes=payload["num_classes"],
            num_base=len(payload["step_classes"][0]),
            num_inc=len(payload["step_classes"][1]) if len(payload["step_classes"]) > 1 else 1,
            seed=payload["seed"],
            class_order=payload["class_order"],
        )
        assert bench.step_classes == payload["step_classes"], "split mismatch on restore"
        return bench
