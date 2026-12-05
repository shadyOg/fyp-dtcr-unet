"""Supervised loss for Task 2, the level-set (boundary) regression head (paper Eq. 9).

    L_LSF = ||f2(x) - T(y)||^2  +  beta * ||grad f2(x) - grad T(y)||^2

T(y) is the ground-truth level set built from the mask (data/level_set.py):
a signed distance that is negative inside the lesion, positive outside and
zero on the boundary. The first term makes f2 regress that map; the second
makes its edges (gradients) line up with the true boundary.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gradients import sobel_gradients


class SupervisedLSFLoss(nn.Module):
    """L_LSF: mean squared error plus a gradient-matching term."""

    def __init__(self, beta: float = 0.5):
        """
        Args:
            beta: Weight of the gradient term (0.5, paper Section 4.6).
        """
        super().__init__()
        self.beta = beta

    def forward(self, pred_lsf: torch.Tensor, target_lsf: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred_lsf: Predicted level set f2(x), (B, 1, H, W), values in [-1, 1].
            target_lsf: Ground-truth level set T(y), (B, 1, H, W), values in [-1, 1].
        """
        loss_value = F.mse_loss(pred_lsf, target_lsf)

        pred_gx, pred_gy = sobel_gradients(pred_lsf)
        targ_gx, targ_gy = sobel_gradients(target_lsf)
        loss_grad = F.mse_loss(pred_gx, targ_gx) + F.mse_loss(pred_gy, targ_gy)

        return loss_value + self.beta * loss_grad
