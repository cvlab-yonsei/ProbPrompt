"""ImageNet100 dataset: a 100-wnid subset of ILSVRC2012 read directly from disk.

Conventions:
- The 100 wnids from ``imagenet100.txt`` are **sorted**, then assigned labels
  0..99 (same convention as published ImageNet100 / mini-ImageNet work).
- We scan only the 100 wnid folders (never the full 1000), and ignore any
  non-directory entries (e.g. the stray ``ILSVRC2012_img_val.tar`` in val/).
- Three splits: ``train`` (train minus proxy-val), ``proxyval`` (held-out
  images from train/, used for search fitness and model selection), ``val``
  (official validation images, final evaluation only).
"""

import random
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from PIL import Image
from torch.utils.data import Dataset

_IMG_EXTENSIONS = (".jpeg", ".jpg", ".png")


def load_wnids(list_path: str) -> List[str]:
    """Read the wnid list (one per line, possibly no trailing newline), sorted."""
    with open(list_path) as f:
        wnids = [line.strip() for line in f if line.strip()]
    assert len(wnids) == len(set(wnids)), "duplicate wnids in list"
    return sorted(wnids)


def _list_images(class_dir: Path) -> List[str]:
    """Deterministically ordered image paths inside one wnid folder."""
    files = [
        str(p)
        for p in class_dir.iterdir()
        if p.is_file() and p.suffix.lower() in _IMG_EXTENSIONS
    ]
    assert files, f"no images under {class_dir}"
    return sorted(files)


class ImageNet100(Dataset):
    """A flat (path, label) dataset over pre-computed sample lists."""

    def __init__(
        self,
        samples: Sequence[Tuple[str, int]],
        transform: Optional[Callable] = None,
    ) -> None:
        self.samples = list(samples)
        self.targets: List[int] = [label for _, label in self.samples]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[object, int]:
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def build_imagenet100_datasets(
    root: str,
    list_path: str,
    proxyval_per_class: int,
    split_seed: int,
    train_tf: Optional[Callable],
    eval_tf: Optional[Callable],
) -> Dict[str, ImageNet100]:
    """Build the three splits.

    The proxy-val subset is carved out of train/ deterministically: per class,
    file names are sorted, shuffled with ``random.Random(split_seed)``, and the
    first ``proxyval_per_class`` go to proxyval.

    Returns:
        {"train": ..., "proxyval": ..., "val": ...}
    """
    root_path = Path(root)
    wnids = load_wnids(list_path)
    assert len(wnids) == 100, f"expected 100 wnids, got {len(wnids)}"

    train_samples: List[Tuple[str, int]] = []
    proxyval_samples: List[Tuple[str, int]] = []
    val_samples: List[Tuple[str, int]] = []
    rng = random.Random(split_seed)

    for label, wnid in enumerate(wnids):
        train_files = _list_images(root_path / "train" / wnid)
        assert len(train_files) > proxyval_per_class, (
            f"{wnid}: {len(train_files)} train images <= proxyval size {proxyval_per_class}"
        )
        rng.shuffle(train_files)
        proxyval_samples += [(p, label) for p in train_files[:proxyval_per_class]]
        train_samples += [(p, label) for p in train_files[proxyval_per_class:]]
        val_samples += [(p, label) for p in _list_images(root_path / "val" / wnid)]

    return {
        "train": ImageNet100(train_samples, train_tf),
        # Same train images, eval transform: used for feature statistics and
        # step-discriminator fitting, where augmentation noise is unwanted.
        "train_eval": ImageNet100(train_samples, eval_tf),
        "proxyval": ImageNet100(proxyval_samples, eval_tf),
        "val": ImageNet100(val_samples, eval_tf),
    }
