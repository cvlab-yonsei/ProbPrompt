"""Train / eval transforms for 224px ImageNet100.

Train and eval transforms are deliberately distinct (the MoE-Adapters4CL cil
code evaluated with the train transform — do not reproduce that).

``strong=True`` (Track A, base training only): RandAugment + ColorJitter +
RandomErasing.  CIL steps keep the weak recipe — 5-class steps have little
data and over-augmentation there hurts more than it helps.
"""

from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def train_transform(strong: bool = False) -> transforms.Compose:
    ops = [
        transforms.RandomResizedCrop(
            224, scale=(0.08, 1.0), interpolation=transforms.InterpolationMode.BICUBIC
        ),
        transforms.RandomHorizontalFlip(),
    ]
    if strong:
        ops += [
            transforms.RandAugment(num_ops=2, magnitude=9),
            transforms.ColorJitter(0.4, 0.4, 0.4),
        ]
    ops += [
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    if strong:
        ops.append(transforms.RandomErasing(p=0.25))
    return transforms.Compose(ops)


def eval_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
