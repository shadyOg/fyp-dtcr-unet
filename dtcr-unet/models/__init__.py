"""Network definitions and the `build_model` factory used by training and evaluation."""

import torch.nn as nn

from .dtcr_resnet import DTCR_ResNetUNet
from .dtcr_unet import DTCR_UNet

ARCHITECTURES = ("dtcr", "dtcr_resnet34")


def build_model(arch: str, in_channels: int = 1, n_classes: int = 1, pretrained: bool = True,
                base_c: int = 64, num_stages: int = 4, bilinear: bool = False) -> nn.Module:
    """Construct a network by name.

    Args:
        arch: "dtcr_resnet34" (our pipeline) or "dtcr" (the paper's network).
        in_channels: Input channels (3 for 2.5D).
        n_classes: Segmentation output channels.
        pretrained: ImageNet weights for the ResNet-34 encoder (dtcr_resnet34 only).
        base_c, num_stages: Width and depth of the paper network (dtcr only).
        bilinear: Bilinear upsampling in the decoder.
    """
    if arch == "dtcr_resnet34":
        return DTCR_ResNetUNet(in_channels=in_channels, n_classes=n_classes, pretrained=pretrained, bilinear=bilinear)
    if arch == "dtcr":
        return DTCR_UNet(in_channels=in_channels, n_classes=n_classes, bilinear=bilinear, base_c=base_c,
                         num_stages=num_stages)
    raise ValueError(f"unknown architecture {arch!r}; expected one of {ARCHITECTURES}")
