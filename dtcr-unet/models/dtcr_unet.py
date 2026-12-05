"""DTCR-U-Net as described in the paper, with a randomly initialised U-Net encoder.

This is the paper's own network ("paper net", 18.65 M parameters, Table 1).
Our final pipeline uses `DTCR_ResNetUNet` (models/dtcr_resnet.py), which keeps
everything here except the encoder. This file also defines the inverse level-set
transform T^{-1} shared by both networks.

Data flow for an input of size H x W (base_c = 64):

    encoder   E1  64 @ H     E2 128 @ H/2     E3 256 @ H/4     E4 512 @ H/8
    MSAA      CCE([E1..E4]) -> MSGS -> AEF      (attention on a 16 x 16 grid)
    bottleneck  concat(E4, AEF resized to H/8) -> 3x3 conv
    decoder   3 up-blocks H/8 -> H/4 -> H/2 -> H, each fed by an MsSC skip
    heads     seg_head -> f1 logits          (Task 1, segmentation)
              lsf_head -> f2 level set       (Task 2, boundary regression)
              T^{-1}(f2) -> probability map  (for the consistency loss)

Paper: "DTCR-U-Net: a dual-task consistency and multi-scale adaptive attention
framework for pneumonia lesion segmentation" (MBEC, 2026).
"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .aef import AttentionEmbeddingFusion
from .cce import ChannelContextualEnhancement
from .decoder import DecoderUpBlock
from .encoder import ConvBlock, EncoderBlock
from .msgs import MultiScaleGlobalSpatial
from .mssc import MultiScaleSkipConnection

# Steepness k of T^{-1}(z) = sigmoid(-k z). The level-set target saturates at
# 8 px (data/level_set.py), so one pixel is 1/8 = 0.125 level-set units and the
# first pixel inside a lesion sits at -0.0625. k = 64 maps it to sigmoid(4) = 0.98,
# so T^{-1}(T(y)) reproduces the mask y almost exactly.
LSF_INVERSE_K = 64.0


def inverse_level_set_transform(z: torch.Tensor, k: float = LSF_INVERSE_K) -> torch.Tensor:
    """T^{-1}(z): convert a level-set map into a lesion probability map (paper Eq. 2).

    The level set is negative inside the lesion (Eq. 1), so sigmoid(-k z) gives
    ~1 inside (z < 0), ~0 outside (z > 0) and 0.5 exactly on the boundary.
    The transform is differentiable, which lets the consistency loss send
    gradients into the level-set head.

    The paper's Eq. 2 also adds two smoothing regularisers R(z), S(z) to T^{-1};
    we leave them out because the gradient terms of L_LSF and L_DTC already
    constrain the smoothness of z.
    """
    return torch.sigmoid(-k * torch.clamp(z, min=-10.0, max=10.0))


def dual_task_heads(seg_head: nn.Module, lsf_head: nn.Module, features: torch.Tensor):
    """Apply both output heads to the final decoder features.

    Returns:
        f1_logits: segmentation logits, clamped to [-20, 20] (sigmoid is already
            0/1 to float precision there; the clamp prevents float16 overflow).
        f2_lsf: level set in [-1, 1] (tanh matches the range of the target T(y)).
        f2_trans: T^{-1}(f2_lsf), the level set as a probability map.
    """
    f1_logits = torch.clamp(seg_head(features), min=-20.0, max=20.0)
    f2_lsf = torch.tanh(lsf_head(features).float())
    return f1_logits, f2_lsf, inverse_level_set_transform(f2_lsf)


def make_lsf_head(in_channels: int, mid_channels: int) -> nn.Sequential:
    """Level-set head: 3x3 conv + BN + ReLU, then a 1x1 conv to one channel.

    It gets one more layer than the 1x1 segmentation head because regressing a
    smooth distance map is a harder target than a per-pixel class score.
    """
    return nn.Sequential(
        nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(mid_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(mid_channels, 1, kernel_size=1),
    )


class DTCR_UNet(nn.Module):
    """The paper's DTCR-U-Net: 4-stage encoder, MSAA attention, MsSC skips, dual heads.

    `num_stages=5` builds the early 5-stage variant. It exists only so that the
    first checkpoint we trained (still used by the web demo in backend/) can be
    loaded; it is not part of the current pipeline.
    """

    def __init__(
        self,
        in_channels: int = 1,
        n_classes: int = 1,
        bilinear: bool = False,
        base_c: int = 64,
        num_stages: int = 4,
    ):
        """
        Args:
            in_channels: Input channels (1 = single slice, 3 = 2.5D).
            n_classes: Segmentation output channels (1: lesion vs background).
            bilinear: Bilinear upsampling in the decoder instead of transposed convolutions.
            base_c: Channels of the first encoder stage; doubled at every stage.
            num_stages: 4 (paper) or 5 (legacy checkpoint).
        """
        super().__init__()
        if num_stages not in (4, 5):
            raise ValueError(f"num_stages must be 4 or 5, got {num_stages}")
        self.in_channels = in_channels
        self.n_classes = n_classes
        self.num_stages = num_stages
        c = base_c

        # ---- Encoder (Eqs. 11-12): E1..E4, channels double as resolution halves
        self.inc = ConvBlock(in_channels, c)          # E1:  64 @ H
        self.down1 = EncoderBlock(c, c * 2)           # E2: 128 @ H/2
        self.down2 = EncoderBlock(c * 2, c * 4)       # E3: 256 @ H/4
        self.down3 = EncoderBlock(c * 4, c * 8)       # E4: 512 @ H/8

        # ---- MSAA attention: CCE -> MSGS -> AEF (Sec. 3.2)
        self.cce = ChannelContextualEnhancement(in_channels_list=[c, c * 2, c * 4, c * 8], proj_dim=128,
                                                token_size=(16, 16))
        self.msgs = MultiScaleGlobalSpatial(in_channels=512, out_channels=128)
        aef_out = AttentionEmbeddingFusion.LEGACY_CHANNELS if num_stages == 5 else 128
        self.aef = AttentionEmbeddingFusion(cce_channels=512, msgs_channels=128, out_channels=aef_out)

        if num_stages == 4:
            # Bottleneck: merge E4 with the attention output
            self.bottleneck_fuse = nn.Sequential(
                nn.Conv2d(c * 8 + 128, c * 8, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(c * 8),
                nn.ReLU(inplace=True),
            )
            # MsSC skips (Eqs. 27-30): [target scale, neighbour, neighbour]
            self.mssc3 = MultiScaleSkipConnection([c * 4, c * 2, c * 8], out_channels=c * 4)   # H/4 from E3, E2, E4
            self.mssc2 = MultiScaleSkipConnection([c * 2, c, c * 4], out_channels=c * 2)       # H/2 from E2, E1, E3
            self.mssc1 = MultiScaleSkipConnection([c, c * 2, c * 4], out_channels=c)           # H   from E1, E2, E3
            # Decoder: H/8 -> H/4 -> H/2 -> H
            self.up1 = DecoderUpBlock(c * 8, c * 4, c * 4, bilinear=bilinear)
            self.up2 = DecoderUpBlock(c * 4, c * 2, c * 2, bilinear=bilinear)
            self.up3 = DecoderUpBlock(c * 2, c, c, bilinear=bilinear)
        else:
            # Legacy 5-stage layout (extra encoder stage, bottleneck at H/16)
            self.down4 = EncoderBlock(c * 8, c * 8)
            self.bottleneck_fuse = nn.Sequential(
                nn.Conv2d(c * 8 + 512, c * 8, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(c * 8),
                nn.ReLU(inplace=True),
            )
            self.mssc4 = MultiScaleSkipConnection([c * 8, c * 4], out_channels=c * 8)
            self.mssc3 = MultiScaleSkipConnection([c * 4, c * 2, c * 8], out_channels=c * 4)
            self.mssc2 = MultiScaleSkipConnection([c * 2, c, c * 4], out_channels=c * 2)
            self.up1 = DecoderUpBlock(c * 8, c * 8, c * 8, bilinear=bilinear)
            self.up2 = DecoderUpBlock(c * 8, c * 4, c * 4, bilinear=bilinear)
            self.up3 = DecoderUpBlock(c * 4, c * 2, c * 2, bilinear=bilinear)
            self.up4 = DecoderUpBlock(c * 2, c, c, bilinear=bilinear)

        # ---- Dual output heads
        self.seg_head = nn.Conv2d(c, n_classes, kernel_size=1)   # Task 1: f1
        self.lsf_head = make_lsf_head(c, c // 2)                 # Task 2: f2

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: CT slices, (B, in_channels, H, W), intensities in [0, 1].

        Returns:
            (f1_logits, f2_lsf, f2_trans), each (B, 1, H, W); see `dual_task_heads`.
        """
        e1 = self.inc(x)
        e2 = self.down1(e1)
        e3 = self.down2(e2)
        e4 = self.down3(e3)

        f_cce = self.cce([e1, e2, e3, e4])     # (B, 512, 16, 16)
        f_aef = self.aef(f_cce, self.msgs(f_cce))

        if self.num_stages == 4:
            # The attention grid is 16 x 16; resize it to E4's size before merging.
            f_aef = F.interpolate(f_aef, size=e4.shape[2:], mode="bilinear", align_corners=True)
            bottleneck = self.bottleneck_fuse(torch.cat([e4, f_aef], dim=1))
            d = self.up1(bottleneck, self.mssc3([e3, e2, e4]))   # H/4
            d = self.up2(d, self.mssc2([e2, e1, e3]))            # H/2
            d = self.up3(d, self.mssc1([e1, e2, e3]))            # H
        else:
            e5 = self.down4(e4)
            f_aef = F.interpolate(f_aef, size=e5.shape[2:], mode="bilinear", align_corners=True)
            bottleneck = self.bottleneck_fuse(torch.cat([e5, f_aef], dim=1))
            d = self.up1(bottleneck, self.mssc4([e4, e3]))
            d = self.up2(d, self.mssc3([e3, e2, e4]))
            d = self.up3(d, self.mssc2([e2, e1, e3]))
            d = self.up4(d, e1)

        return dual_task_heads(self.seg_head, self.lsf_head, d)
