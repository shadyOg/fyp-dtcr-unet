"""Attention Embedding Fusion (AEF), last stage of the MSAA attention (paper Sec. 3.2.4, Eqs. 22-26).

Combines the two attention results into one feature map:
    F_CCE  (channel attention, 512 ch)  ->  1x1 conv  ->  F'_CCE  (C ch)
    F_MSGS (spatial attention, 128 ch)  ->  1x1 conv  ->  F'_MSGS (C ch)

    A_c = softmax over channels of a linear map of GAP(F'_CCE)     (Eq. 24)  "which channels"
    A_s = softmax over positions of a 1x1 conv of F'_MSGS          (Eq. 25)  "which positions"
    F_AEF = A_c * F'_CCE + A_s * F'_MSGS                            (Eq. 26)

A softmax over 128 channels gives weights averaging 1/128, and over 256
positions weights averaging 1/256. Both are rescaled to average 1 so neither
branch is shrunk and the two contribute on an equal footing.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv1x1_bn_relu(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class AttentionEmbeddingFusion(nn.Module):
    """Fuses the CCE (channel) and MSGS (spatial) representations with learned attention weights."""

    # out_channels value used by the legacy 5-stage DTCR_UNet (see dtcr_unet.py).
    LEGACY_CHANNELS = 512

    def __init__(self, cce_channels: int = 512, msgs_channels: int = 128, out_channels: int = 128):
        """
        Args:
            cce_channels: Channels of F_CCE (512).
            msgs_channels: Channels of F_MSGS (128).
            out_channels: Common channel count C of the fused output (128, Eqs. 22-23).
        """
        super().__init__()
        self.out_channels = out_channels
        self.legacy = out_channels == self.LEGACY_CHANNELS

        # Eqs. 22-23: bring both inputs to C channels
        self.cce_align = _conv1x1_bn_relu(cce_channels, out_channels)
        self.msgs_align = _conv1x1_bn_relu(msgs_channels, out_channels)

        if not self.legacy:
            self.channel_proj = nn.Linear(out_channels, out_channels, bias=False)   # Eq. 24
            self.spatial_conv = nn.Conv2d(out_channels, 1, kernel_size=1, bias=False)  # Eq. 25
            # Paper Sec. 3.2.4: attention weights start from N(0, 0.01^2), i.e. nearly
            # uniform attention at the start of training.
            nn.init.normal_(self.channel_proj.weight, mean=0.0, std=0.01)
            nn.init.normal_(self.spatial_conv.weight, mean=0.0, std=0.01)
        else:
            self.spatial_conv = nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False)
            nn.init.normal_(self.spatial_conv.weight, mean=0.0, std=0.01)

    def forward(self, f_cce: torch.Tensor, f_msgs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            f_cce: CCE output, (B, cce_channels, H, W).
            f_msgs: MSGS output, (B, msgs_channels, H, W).

        Returns:
            F_AEF, (B, out_channels, H, W).
        """
        f_cce_p = self.cce_align(f_cce)       # F'_CCE
        f_msgs_p = self.msgs_align(f_msgs)    # F'_MSGS

        if self.legacy:
            # Formulation of the early 5-stage model, kept only so its checkpoint still loads.
            a_c = F.softmax(f_cce_p.mean(dim=(2, 3)), dim=1)[..., None, None]
            a_s = F.softmax(self.spatial_conv(f_msgs_p), dim=1)
            return a_c * f_cce_p + a_s * f_msgs_p

        b, c, h, w = f_msgs_p.shape
        # Channel weights A_c (Eq. 24), rescaled to mean 1
        a_c = F.softmax(self.channel_proj(f_cce_p.mean(dim=(2, 3))), dim=1)[..., None, None] * c
        # Spatial weights A_s (Eq. 25): softmax over the H*W positions, rescaled to mean 1
        a_s = F.softmax(self.spatial_conv(f_msgs_p).view(b, 1, -1), dim=-1).view(b, 1, h, w) * (h * w)
        # Eq. 26
        return a_c * f_cce_p + a_s * f_msgs_p
