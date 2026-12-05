"""Multi-Scale Global Spatial (MSGS), second stage of the MSAA attention (paper Sec. 3.2.3, Eqs. 17-21).

CCE decided *which channels* matter; MSGS decides *where* in the image to look.

Steps:
  1. Spatial self-attention: each of the 16 x 16 = 256 grid positions attends to
     every other position, so a lesion in one lung can be related to similar
     texture anywhere else in the slice (global context that plain convolutions,
     with their local receptive field, do not have).
  2. Residual connection from the input (projected to C = 128 channels).
  3. Multi-scale filtering: parallel 3x3, 5x5 and 7x7 convolutions capture
     small, medium and large structures; their outputs are mixed with learnable
     softmax weights alpha_s.

Input (B, 512, 16, 16) from CCE -> output (B, 128, 16, 16).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv_bn_relu(channels: int, kernel_size: int) -> nn.Sequential:
    """Same-size k x k convolution + BatchNorm + ReLU."""
    return nn.Sequential(
        nn.Conv2d(channels, channels, kernel_size=kernel_size, padding=kernel_size // 2, bias=False),
        nn.BatchNorm2d(channels),
        nn.ReLU(inplace=True),
    )


class MultiScaleGlobalSpatial(nn.Module):
    """Spatial self-attention followed by learnable 3/5/7 multi-scale convolution fusion."""

    def __init__(self, in_channels: int = 512, out_channels: int = 128):
        """
        Args:
            in_channels: Channels of the CCE output (C_sigma = 512).
            out_channels: Working channel count C (128).
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        # 1x1 convolutions producing queries, keys and values (Eq. 17)
        self.q_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.k_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.v_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)

        # Shortcut: projects the 512-channel input to 128 so it can be added (Eq. 20)
        self.res_proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

        # Parallel multi-scale filters (Eq. 21)
        self.conv3x3 = _conv_bn_relu(out_channels, 3)
        self.conv5x5 = _conv_bn_relu(out_channels, 5)
        self.conv7x7 = _conv_bn_relu(out_channels, 7)
        self.scale_weights = nn.Parameter(torch.ones(3) / 3.0)   # alpha_s, start equal

    def forward(self, f_cce: torch.Tensor) -> torch.Tensor:
        """
        Args:
            f_cce: CCE output, (B, 512, H, W).

        Returns:
            F_MSGS, (B, 128, H, W).
        """
        # float32 for the attention, as in CCE (softmax over float16 overflows)
        with torch.amp.autocast(device_type="cuda", enabled=False):
            f_cce = f_cce.float()
            b, _, h, w = f_cce.shape
            n = h * w

            # 1. Spatial attention (Eqs. 17-19): similarity between every pair of positions
            q_s = self.q_conv(f_cce).view(b, self.out_channels, n)       # (B, C, N)
            k_s = self.k_conv(f_cce).view(b, self.out_channels, n)
            v_s = self.v_conv(f_cce).view(b, self.out_channels, n)
            sim = torch.bmm(q_s.transpose(1, 2), k_s) / (self.out_channels ** 0.5)   # (B, N, N)
            m_s = F.softmax(sim, dim=-1)

            # 2. Weighted sum of values + residual (Eq. 20)
            attended = torch.bmm(v_s, m_s.transpose(1, 2)).view(b, self.out_channels, h, w)
            f_msgs = attended + self.res_proj(f_cce)

            # 3. Multi-scale fusion with softmax-normalised weights (Eq. 21)
            alpha = F.softmax(self.scale_weights, dim=0)
            f_multi = (
                alpha[0] * self.conv3x3(f_msgs)
                + alpha[1] * self.conv5x5(f_msgs)
                + alpha[2] * self.conv7x7(f_msgs)
            )
        return f_multi
