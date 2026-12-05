"""DTCR-U-Net on an ImageNet-pretrained ResNet-34 encoder: the network of our final pipeline.

Everything from the paper is kept: MSAA attention (CCE -> MSGS -> AEF) on the
multi-scale encoder features, MsSC skip connections, and the dual heads
(segmentation f1, level set f2, inverse transform T^{-1}(f2)). Only the encoder
changes, from a randomly initialised U-Net encoder to a ResNet-34 pretrained on
ImageNet (torchvision weights IMAGENET1K_V1).

Why: we have a few hundred annotated patients. Starting from filters that
already detect edges, textures and shapes (transfer learning) is the standard
remedy for small medical datasets; it raised our test Dice from 42 % to 52 %
in round 4, together with 512 px input.

Input: 3 channels in [0, 1], the slice and its two neighbours (2.5D), which
map naturally onto the three RGB input filters of the pretrained network.
"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet34_Weights, resnet34

from .aef import AttentionEmbeddingFusion
from .cce import ChannelContextualEnhancement
from .decoder import DecoderUpBlock
from .dtcr_unet import dual_task_heads, make_lsf_head
from .encoder import ConvBlock
from .msgs import MultiScaleGlobalSpatial
from .mssc import MultiScaleSkipConnection

# Channel statistics of ImageNet; inputs are normalised with them because the
# pretrained filters were trained on images normalised this way.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Parameter-name prefixes of the pretrained layers. train.py gives these a
# smaller learning rate (fine-tuning) than the newly initialised layers.
PRETRAINED_PREFIXES = ("stem1.", "layer1.", "layer2.", "layer3.", "layer4.")


class DTCR_ResNetUNet(nn.Module):
    """DTCR-U-Net with a ResNet-34 encoder.

    Encoder features for an H x W input:
        e0  32 @ H      extra full-resolution conv block (new; ResNet starts at H/2,
                        and tiny nodules need full-resolution detail in the decoder)
        e1  64 @ H/2    ResNet stem: 7x7 conv stride 2 + BN + ReLU
        e2  64 @ H/4    max-pool + layer1
        e3 128 @ H/8    layer2
        e4 256 @ H/16   layer3
        e5 512 @ H/32   layer4

    MSAA runs on e2..e5 (64, 128, 256, 512 channels: the same widths as the
    paper encoder's E1..E4). The decoder climbs back H/32 -> H in five steps.
    """

    def __init__(self, in_channels: int = 3, n_classes: int = 1, pretrained: bool = True, bilinear: bool = False):
        """
        Args:
            in_channels: 3 (2.5D) or 1 (a single slice, copied to the three RGB channels).
            n_classes: Segmentation output channels.
            pretrained: Load the ImageNet weights (False only for tests / ablations).
            bilinear: Bilinear upsampling in the decoder instead of transposed convolutions.
        """
        super().__init__()
        self.in_channels = in_channels
        self.n_classes = n_classes
        backbone = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)

        # Not saved in checkpoints (persistent=False): they are constants.
        self.register_buffer("img_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("img_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

        # ---- Encoder: full-resolution block + the ResNet-34 layers (its avg-pool and fc are dropped)
        self.stem0 = ConvBlock(in_channels, 32)
        self.stem1 = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.pool = backbone.maxpool
        self.layer1, self.layer2 = backbone.layer1, backbone.layer2
        self.layer3, self.layer4 = backbone.layer3, backbone.layer4

        # ---- MSAA attention + bottleneck (as in DTCR_UNet)
        self.cce = ChannelContextualEnhancement(in_channels_list=[64, 128, 256, 512], proj_dim=128, token_size=(16, 16))
        self.msgs = MultiScaleGlobalSpatial(in_channels=512, out_channels=128)
        self.aef = AttentionEmbeddingFusion(cce_channels=512, msgs_channels=128, out_channels=128)
        self.bottleneck_fuse = nn.Sequential(
            nn.Conv2d(512 + 128, 512, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

        # ---- MsSC skips: [target scale, finer neighbour, coarser neighbour]
        self.mssc4 = MultiScaleSkipConnection([256, 128, 512], out_channels=256)   # H/16 from e4, e3, e5
        self.mssc3 = MultiScaleSkipConnection([128, 64, 256], out_channels=128)    # H/8  from e3, e2, e4
        self.mssc2 = MultiScaleSkipConnection([64, 64, 128], out_channels=64)      # H/4  from e2, e1, e3
        self.mssc1 = MultiScaleSkipConnection([64, 32, 64], out_channels=64)       # H/2  from e1, e0, e2

        # ---- Decoder: H/32 -> H/16 -> H/8 -> H/4 -> H/2 -> H
        self.up4 = DecoderUpBlock(512, 256, 256, bilinear=bilinear)
        self.up3 = DecoderUpBlock(256, 128, 128, bilinear=bilinear)
        self.up2 = DecoderUpBlock(128, 64, 64, bilinear=bilinear)
        self.up1 = DecoderUpBlock(64, 64, 64, bilinear=bilinear)
        self.up0 = DecoderUpBlock(64, 32, 32, bilinear=bilinear)   # last skip is e0 itself

        # ---- Dual heads
        self.seg_head = nn.Conv2d(32, n_classes, kernel_size=1)
        self.lsf_head = make_lsf_head(32, 32)

    def _imagenet_normalise(self, x: torch.Tensor) -> torch.Tensor:
        """Bring the [0, 1] input to 3 channels with ImageNet statistics for the pretrained layers."""
        if x.size(1) == 1:
            x = x.expand(-1, 3, -1, -1)
        elif x.size(1) != 3:
            raise ValueError(f"expected 1 or 3 input channels, got {x.size(1)}")
        return (x - self.img_mean) / self.img_std

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, in_channels, H, W) in [0, 1]; H and W divisible by 32.

        Returns:
            (f1_logits, f2_lsf, f2_trans), each (B, 1, H, W).
        """
        e0 = self.stem0(x)                                  # new block sees the raw [0, 1] input
        e1 = self.stem1(self._imagenet_normalise(x))
        e2 = self.layer1(self.pool(e1))
        e3 = self.layer2(e2)
        e4 = self.layer3(e3)
        e5 = self.layer4(e4)

        f_cce = self.cce([e2, e3, e4, e5])
        f_aef = self.aef(f_cce, self.msgs(f_cce))           # float32 (attention ran in float32)
        f_aef = F.interpolate(f_aef.to(e5.dtype), size=e5.shape[2:], mode="bilinear", align_corners=False)
        bottleneck = self.bottleneck_fuse(torch.cat([e5, f_aef], dim=1))

        d = self.up4(bottleneck, self.mssc4([e4, e3, e5]))
        d = self.up3(d, self.mssc3([e3, e2, e4]))
        d = self.up2(d, self.mssc2([e2, e1, e3]))
        d = self.up1(d, self.mssc1([e1, e0, e2]))
        d = self.up0(d, e0)

        return dual_task_heads(self.seg_head, self.lsf_head, d)
