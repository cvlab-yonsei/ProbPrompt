"""ResNet-18 backbone helpers (torchvision-based, no pretrained weights).

The backbone is used as a feature extractor (fc replaced by Identity); the
classifier is an external :class:`IncrementalCosineHead`.
"""

from typing import List

import torch.nn as nn
from torchvision.models import resnet18

RESNET18_FEATURE_DIM = 512


def build_resnet18(cifar_stem: bool = False) -> nn.Module:
    """ResNet-18 feature extractor: forward(x) -> [B, 512].

    ``cifar_stem=True`` swaps the 7x7/s2 + maxpool stem for a 3x3/s1 conv and
    drops the pooling — the standard 32x32 variant used by CIFAR CIL papers.
    Default is unchanged (224px ImageNet stem).
    """
    model = resnet18(weights=None)
    model.fc = nn.Identity()
    if cifar_stem:
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
    return model


def backbone_bn_modules(backbone: nn.Module) -> List[nn.BatchNorm2d]:
    return [m for m in backbone.modules() if isinstance(m, nn.BatchNorm2d)]


def unfreeze_backbone_part(backbone: nn.Module, part: str) -> None:
    """Re-enable gradients for a chosen backbone region after freezing.

    "layer4": the last stage's convs + BN affine (controlled representation
    adaptation, Track A); "bn": all BN affine parameters.
    """
    assert part in ("layer4", "bn")
    if part == "layer4":
        for p in backbone.layer4.parameters():
            p.requires_grad = True
    else:
        for bn in backbone_bn_modules(backbone):
            bn.weight.requires_grad = True
            bn.bias.requires_grad = True


def freeze_backbone(backbone: nn.Module, bn_affine_trainable: bool = True) -> None:
    """Freeze all backbone parameters; optionally keep BN gamma/beta trainable.

    Note: BN *running statistics* are controlled separately — during frozen
    training the caller must keep BN modules in eval() mode (see
    trainer.train_one_epoch's ``bn_eval_modules``) so running mean/var do not
    drift with the incremental data distribution.
    """
    for p in backbone.parameters():
        p.requires_grad = False
    if bn_affine_trainable:
        for bn in backbone_bn_modules(backbone):
            assert bn.affine, "BN without affine cannot be made trainable"
            bn.weight.requires_grad = True
            bn.bias.requires_grad = True
