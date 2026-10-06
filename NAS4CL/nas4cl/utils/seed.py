"""Reproducibility helpers: single entry point to seed every RNG we use."""

import random

import numpy as np
import torch


def set_random_seeds(seed: int, deterministic: bool = False) -> None:
    """Seed python/numpy/torch(+cuda) RNGs.

    Args:
        seed: base seed applied to all generators.
        deterministic: if True, force cudnn deterministic mode (slower);
            otherwise enable cudnn benchmark for speed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def seeded_generator(seed: int) -> torch.Generator:
    """A dedicated torch.Generator (e.g., for DataLoader shuffling)."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator
