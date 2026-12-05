"""Decoder upsampling block of the U-Net."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import ConvBlock


class DecoderUpBlock(nn.Module):
    """Double the resolution of a deep feature map and merge it with a skip connection.

    Steps: upsample x by 2 -> concatenate with the skip features -> ConvBlock.
    Upsampling is a learned 2x2 transposed convolution (default, which also
    halves the channels) or fixed bilinear interpolation (`bilinear=True`).
    """

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int, bilinear: bool = False):
        """
        Args:
            in_channels: Channels of the deep feature map being upsampled.
            skip_channels: Channels of the skip-connection feature map.
            out_channels: Channels produced by the block.
            bilinear: Use bilinear interpolation instead of a transposed convolution.
        """
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = ConvBlock(in_channels + skip_channels, out_channels)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = ConvBlock(in_channels // 2 + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Deep feature map, (B, in_channels, H, W).
            skip: Skip-connection feature map, (B, skip_channels, 2H, 2W).
        """
        x = self.up(x)
        # Odd input sizes can leave a one-pixel mismatch after upsampling.
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=True)
        return self.conv(torch.cat([skip, x], dim=1))
