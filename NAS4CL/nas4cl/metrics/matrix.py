"""Accuracy matrix and derived CIL metrics.

``A[t, k]`` = rank-1 accuracy on step-k's samples measured after training step
t, with predictions restricted to classes seen up to t (via head masking).

Derived metrics (all computed post-hoc from the matrix):
- ``seen_acc[t]``: sample-weighted rank-1 over all seen samples at step t —
  the protocol's per-step metric.
- ``avg_inc_acc``: mean over steps of seen_acc — the protocol's final metric.
- ``forgetting[t]`` (GEM definition): mean_{k<t} (A[k,k] - A[t,k]).  Note this
  deliberately excludes the just-trained step (avalanche's StreamForgetting
  includes it, diluting the value — we do not follow that).
- ``bwt``: -forgetting at the final step.
"""

import math
from typing import Dict, List, Optional

import numpy as np


class AccuracyMatrix:
    def __init__(self, num_steps: int) -> None:
        self.num_steps = num_steps
        self.acc = np.full((num_steps, num_steps), np.nan)  # [T, T]
        self.counts = np.zeros(num_steps, dtype=np.int64)  # samples per step-k

    def record(self, train_step: int, eval_step: int, accuracy: float, num_samples: int) -> None:
        assert 0.0 <= accuracy <= 1.0
        assert eval_step <= train_step, "cannot evaluate a future step"
        self.acc[train_step, eval_step] = accuracy
        if self.counts[eval_step] == 0:
            self.counts[eval_step] = num_samples
        else:
            assert self.counts[eval_step] == num_samples, "eval-set size changed between steps"

    def seen_acc(self, train_step: int) -> float:
        """Sample-weighted rank-1 over all samples of steps 0..train_step."""
        row = self.acc[train_step, : train_step + 1]
        weights = self.counts[: train_step + 1]
        assert not np.isnan(row).any(), f"missing evaluations at step {train_step}"
        return float((row * weights).sum() / weights.sum())

    def old_new_acc(self, train_step: int) -> Dict[str, Optional[float]]:
        """Decompose step-t accuracy into old (k<t) and new (k=t) parts."""
        new = float(self.acc[train_step, train_step])
        if train_step == 0:
            return {"old_acc": None, "new_acc": new}
        row = self.acc[train_step, :train_step]
        weights = self.counts[:train_step]
        return {"old_acc": float((row * weights).sum() / weights.sum()), "new_acc": new}

    def forgetting(self, train_step: int) -> Optional[float]:
        """GEM-style forgetting: mean_{k<t} (A[k,k] - A[t,k]); None at t=0."""
        if train_step == 0:
            return None
        drops = [self.acc[k, k] - self.acc[train_step, k] for k in range(train_step)]
        assert not any(math.isnan(d) for d in drops)
        return float(np.mean(drops))

    def avg_inc_acc(self, upto_step: Optional[int] = None) -> float:
        """Mean of seen_acc over steps 0..upto_step (protocol final metric)."""
        last = self.num_steps - 1 if upto_step is None else upto_step
        return float(np.mean([self.seen_acc(t) for t in range(last + 1)]))

    def step_record(self, train_step: int) -> Dict:
        """One JSON-ready record summarizing metrics after training ``train_step``."""
        forgetting = self.forgetting(train_step)
        record = {
            "step": train_step,
            "seen_acc": self.seen_acc(train_step),
            "avg_inc_acc": self.avg_inc_acc(train_step),
            "forgetting": forgetting,
            "bwt": None if forgetting is None else -forgetting,
            "per_step_acc": [float(a) for a in self.acc[train_step, : train_step + 1]],
        }
        record.update(self.old_new_acc(train_step))
        return record

    def to_json(self) -> Dict:
        return {
            "acc_matrix": np.where(np.isnan(self.acc), None, self.acc).tolist(),
            "counts": self.counts.tolist(),
        }
