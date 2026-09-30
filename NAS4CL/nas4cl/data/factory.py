"""Dataset dispatcher.

Additive: the ImageNet100 helpers keep their own call sites untouched; only the
cold-start CIFAR experiments go through here.
"""

from typing import Dict

from nas4cl.data.cifar100 import ICARL_CLASS_ORDER, build_cifar100_datasets
from nas4cl.data.imagenet100 import build_imagenet100_datasets
from nas4cl.data.transforms import eval_transform, train_transform


def build_datasets(cfg) -> Dict:
    """{"train", "train_eval", "proxyval", "val"} for the configured dataset."""
    name = cfg.data.dataset
    if name == "imagenet100":
        return build_imagenet100_datasets(
            cfg.data.root,
            cfg.data.imagenet100_list,
            cfg.data.proxyval_per_class,
            split_seed=cfg.seed,
            train_tf=train_transform(strong=cfg.data.strong_aug),
            eval_tf=eval_transform(),
        )
    if name == "cifar100":
        return build_cifar100_datasets(
            cfg.data.cifar_root, cfg.data.proxyval_per_class, split_seed=cfg.seed
        )
    raise ValueError(f"unknown dataset '{name}'")


def class_order_for(cfg):
    """Fixed class order when the protocol prescribes one (CIFAR: iCaRL order),
    otherwise None so CILBenchmark draws its seeded permutation."""
    if cfg.data.dataset == "cifar100" and cfg.data.use_icarl_order:
        return list(ICARL_CLASS_ORDER)
    return None
