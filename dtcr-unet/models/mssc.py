"""Multi-Scale Skip Connection (MsSC) (paper Sec. 3.3, Eqs. 27-30).

A plain U-Net passes each encoder stage straight to the decoder stage of the
same size. MsSC instead builds each skip from three neighbouring encoder
scales, which narrows the "semantic gap" between shallow encoder features
(edges, texture) and deep decoder features (what is lesion):

    inputs:  F_low  (target scale, decides the output size)
             F_mid  (a neighbouring scale)
             F_high (the coarser, more semantic scale)

    dense    = Conv3x3( concat(resize(F_low), resize(F_mid), resize(F_high)) )   Eq. 29
    residual = proj(F_low) + H(resize(F_high))                                  Eq. 28
    output   = a1 * Conv3x3(dense) + a2 * Conv5x5(dense) + residual             Eq. 30

The weights a1, a2 are learnable (softmax-normalised). Every input is first
reduced to out_channels / 3 channels with a 1x1 conv and only then resized:
cheaper in memory than resizing the full-width maps.
"""

from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleSkipConnection(nn.Module):
    """Builds one decoder skip from several encoder scales (dense + residual + multi-scale conv)."""

    def __init__(self, in_channels_list: Sequence[int], out_channels: int):
        """
        Args:
            in_channels_list: Channels of the routed features [F_low, ..., F_high];
                F_low (first) sets the output resolution.
            out_channels: Channels of the skip passed to the decoder.
        """
        super().__init__()
        self.out_channels = out_channels
        share = out_channels // len(in_channels_list)   # channels each input keeps in the concat

        # 1x1 reduction of each input to `share` channels (skipped if it is already that narrow)
        self.channel_projs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_c, share, kernel_size=1, bias=False),
                nn.BatchNorm2d(share),
                nn.ReLU(inplace=True),
            ) if in_c > share else nn.Identity()
            for in_c in in_channels_list
        ])
        concat_channels = sum(min(in_c, share) for in_c in in_channels_list)

        # Dense fusion F(concat(...)) (Eq. 29)
        self.dense_conv = nn.Sequential(
            nn.Conv2d(concat_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        # Residual paths (Eq. 28): H(F_high) and a channel match for F_low
        self.high_transform = nn.Sequential(
            nn.Conv2d(in_channels_list[-1], out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.low_proj = nn.Sequential(
            nn.Conv2d(in_channels_list[0], out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        ) if in_channels_list[0] != out_channels else nn.Identity()

        # Multi-scale refinement with adaptive weights (Eq. 30)
        self.conv3x3 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.conv5x5 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.alpha = nn.Parameter(torch.ones(2) / 2.0)

    @staticmethod
    def _resize(x: torch.Tensor, size) -> torch.Tensor:
        return x if x.shape[2:] == size else F.interpolate(x, size=size, mode="bilinear", align_corners=True)

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            features: [F_low, ..., F_high]; the output has F_low's height and width.

        Returns:
            Skip feature map, (B, out_channels, H_low, W_low).
        """
        size = features[0].shape[2:]

        # Dense path (Eq. 29): reduce channels, bring to F_low's size, concatenate, fuse
        aligned = [self._resize(proj(f), size) for proj, f in zip(self.channel_projs, features)]
        f_dense = self.dense_conv(torch.cat(aligned, dim=1))

        # Residual path (Eq. 28)
        f_res = self.low_proj(features[0]) + self.high_transform(self._resize(features[-1], size))

        # Multi-scale aggregation (Eq. 30)
        alpha = F.softmax(self.alpha, dim=0)
        return alpha[0] * self.conv3x3(f_dense) + alpha[1] * self.conv5x5(f_dense) + f_res
