"""CIFAR-100 wrapped in our three-split interface.

Used only by the cold-start / equal-split experiments that mirror the
BiCyc/AdaGauss protocol; the ImageNet100 path is untouched.

Splits mirror `imagenet100.py`: ``train`` (train minus proxy-val), ``train_eval``
(same images, eval transform), ``proxyval`` (held out from train, for search
fitness), ``val`` (official test set, final evaluation only).
"""

import random
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from torch.utils.data import Dataset
from torchvision.datasets import CIFAR100

# iCaRL class order used by FACIL/BiCyc (dataset_config.py::cifar100_icarl).
ICARL_CLASS_ORDER: Tuple[int, ...] = (
    68, 56, 78, 8, 23, 84, 90, 65, 74, 76, 40, 89, 3, 92, 55, 9, 26, 80, 43, 38,
    58, 70, 77, 1, 85, 19, 17, 50, 28, 53, 13, 81, 45, 82, 6, 59, 83, 16, 15, 44,
    91, 41, 72, 60, 79, 52, 20, 10, 31, 54, 37, 95, 14, 71, 96, 98, 97, 2, 64, 66,
    42, 22, 35, 86, 24, 34, 87, 21, 99, 0, 88, 27, 18, 94, 11, 12, 47, 25, 30, 46,
    62, 69, 36, 61, 7, 63, 75, 5, 32, 4, 51, 48, 73, 93, 39, 67, 29, 49, 57, 33,
)

CIFAR_MEAN = (0.5071, 0.4866, 0.4409)
CIFAR_STD = (0.2009, 0.1984, 0.2023)


class ArrayDataset(Dataset):
    """(uint8 HWC images, labels) with a torchvision transform."""

    def __init__(self, images: np.ndarray, targets: Sequence[int], transform: Optional[Callable]) -> None:
        self.images = images
        self.targets: List[int] = list(targets)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int):
        from PIL import Image

        image = Image.fromarray(self.images[index])
        if self.transform is not None:
            image = self.transform(image)
        return image, self.targets[index]


def cifar_train_transform():
    from torchvision import transforms

    return transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])


def cifar_eval_transform():
    from torchvision import transforms

    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])


def build_cifar100_datasets(
    root: str,
    proxyval_per_class: int,
    split_seed: int,
) -> Dict[str, ArrayDataset]:
    """Three splits over CIFAR-100. ``root`` must contain ``cifar-100-python``."""
    train = CIFAR100(root, train=True, download=False)
    test = CIFAR100(root, train=False, download=False)
    train_images, train_targets = train.data, list(train.targets)

    by_class: Dict[int, List[int]] = {}
    for index, target in enumerate(train_targets):
        by_class.setdefault(target, []).append(index)

    rng = random.Random(split_seed)
    proxy_idx, keep_idx = [], []
    for class_id in sorted(by_class):
        pool = sorted(by_class[class_id])
        rng.shuffle(pool)
        assert len(pool) > proxyval_per_class, f"class {class_id}: too few images"
        proxy_idx += pool[:proxyval_per_class]
        keep_idx += pool[proxyval_per_class:]

    def subset(indices: Sequence[int], transform):
        return ArrayDataset(
            train_images[list(indices)], [train_targets[i] for i in indices], transform
        )

    return {
        "train": subset(keep_idx, cifar_train_transform()),
        "train_eval": subset(keep_idx, cifar_eval_transform()),
        "proxyval": subset(proxy_idx, cifar_eval_transform()),
        "val": ArrayDataset(test.data, list(test.targets), cifar_eval_transform()),
    }
