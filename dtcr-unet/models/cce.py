"""Channel Contextual Enhancement (CCE), first stage of the MSAA attention (paper Sec. 3.2.1-3.2.2, Eqs. 11-16).

Goal: let the features of all encoder scales exchange information, and learn
which feature channels matter.

Steps:
  1. Multi-scale feature embedding (MSFE): project each of the four encoder
     outputs to C = 128 channels with a 1x1 conv and average-pool it to a common
     16 x 16 grid, so all scales can be stacked: 4 x 128 = 512 channels.
  2. Add a learnable positional encoding.
  3. Channel self-attention: every channel is a "token" (a 256-long vector, one
     value per grid cell). Each channel attends to every other channel, so a
     fine-scale texture channel can borrow context from a coarse semantic one.
     The 512 x 512 similarity matrix is instance-normalised before the softmax.
  4. Global channel pooling (GCP) calibration: a per-channel scale (gamma, in
     0..1) and shift (beta) predicted from the channel averages re-weights the
     channels, like a squeeze-and-excitation block.

Output: (B, 512, 16, 16), passed on to MSGS and AEF.
"""

from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelContextualEnhancement(nn.Module):
    """Cross-scale channel self-attention with GCP re-calibration."""

    def __init__(
        self,
        in_channels_list: Sequence[int] = (64, 128, 256, 512),
        proj_dim: int = 128,
        token_size: Tuple[int, int] = (16, 16),
    ):
        """
        Args:
            in_channels_list: Channels of the four encoder feature maps, finest first.
            proj_dim: Common channel count C each scale is projected to (128, Eq. 11).
            token_size: Grid (h0, w0) every scale is pooled to; d = h0 * w0 values per channel.
        """
        super().__init__()
        self.proj_dim = proj_dim
        self.token_size = token_size
        self.full_dim = len(in_channels_list) * proj_dim   # C_sigma = 4 x 128 = 512
        seq_len = token_size[0] * token_size[1]             # d = 16 x 16 = 256

        # Step 1: one 1x1 projection per encoder scale (Eq. 11)
        self.align_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_c, proj_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(proj_dim),
                nn.ReLU(inplace=True),
            )
            for in_c in in_channels_list
        ])

        # Step 2: learnable positional encoding, small random init (ViT convention)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.full_dim, seq_len))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # Step 3: query / key / value projections for channel attention (Eq. 14)
        self.q_proj = nn.Linear(self.full_dim, self.full_dim, bias=False)
        self.k_proj = nn.Linear(self.full_dim, self.full_dim, bias=False)
        self.v_proj = nn.Linear(self.full_dim, self.full_dim, bias=False)
        self.inst_norm = nn.InstanceNorm1d(self.full_dim)

        # Step 4: GCP calibration (Eq. 16), bottleneck MLPs with reduction 4
        self.fc_gamma = nn.Sequential(
            nn.Linear(self.full_dim, self.full_dim // 4),
            nn.ReLU(inplace=True),
            nn.Linear(self.full_dim // 4, self.full_dim),
            nn.Sigmoid(),
        )
        self.fc_beta = nn.Sequential(
            nn.Linear(self.full_dim, self.full_dim // 4),
            nn.ReLU(inplace=True),
            nn.Linear(self.full_dim // 4, self.full_dim),
        )

    def forward(self, encoder_features: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            encoder_features: The four encoder outputs [E1, E2, E3, E4], finest first.

        Returns:
            F_CCE of shape (B, 512, 16, 16).
        """
        # Attention is computed in float32 even under mixed precision: softmax over
        # large dot products overflows float16.
        with torch.amp.autocast(device_type="cuda", enabled=False):
            b = encoder_features[0].size(0)

            # 1. Project every scale to C channels and pool to the common grid (Eqs. 11-13)
            tokens = [
                F.adaptive_avg_pool2d(conv(feat.float()), self.token_size)
                for conv, feat in zip(self.align_convs, encoder_features)
            ]
            t_sigma = torch.cat(tokens, dim=1).flatten(2)          # (B, 512, 256)

            # 2. Positional encoding
            t_sigma = t_sigma + self.pos_embed

            # 3. Channel self-attention (Eqs. 14-15). nn.Linear acts on the last axis,
            #    so transpose to (B, 256, 512), project, and transpose back.
            t_trans = t_sigma.transpose(1, 2)
            q_c = self.q_proj(t_trans).transpose(1, 2)              # (B, 512, 256)
            k_c = self.k_proj(t_trans).transpose(1, 2)
            v_c = self.v_proj(t_trans).transpose(1, 2)

            sim = torch.bmm(q_c, k_c.transpose(1, 2)) / (self.full_dim ** 0.5)   # (B, 512, 512)
            m_c = F.softmax(self.inst_norm(sim), dim=-1)
            attended = torch.bmm(m_c, v_c) + t_sigma                # residual connection

            # 4. GCP calibration (Eq. 16): per-channel scale and shift
            channel_mean = attended.mean(dim=-1)                    # (B, 512)
            gamma = self.fc_gamma(channel_mean).unsqueeze(-1)       # (B, 512, 1)
            beta = self.fc_beta(channel_mean).unsqueeze(-1)
            f_cce = gamma * attended + beta

        return f_cce.view(b, self.full_dim, *self.token_size)
