"""Dual-task consistency loss and the total training objective (paper Eqs. 4-7 and 10).

The network has two heads that describe the same lesion in two ways:
    f1(x)         segmentation probability map (Task 1)
    f2(x)         level set / signed distance map (Task 2)
    T^{-1}(f2(x)) the level set converted back into a probability map

L_DTC asks the two descriptions to agree. It needs no ground truth, which is
why the paper uses it for semi-supervised learning. In our final pipeline every
training slice is labelled, so L_DTC acts as a regulariser: it couples the
region view (f1) with the boundary view (f2).

    L_total = L_seg + L_LSF + lambda_d(t) * L_DTC                    (Eq. 10)
"""

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gradients import sobel_gradients
from .lsf_loss import SupervisedLSFLoss
from .seg_loss import SupervisedSegLoss


def get_dynamic_consistency_weight(current_epoch: float, max_epochs: int, max_weight: float = 1.0) -> float:
    """Gaussian ramp-up lambda_d(t) = max_weight * exp(-5 (1 - t / t_max)^2)   (Eq. 10).

    The weight starts near zero (exp(-5) = 0.007) and reaches `max_weight` at the
    end of training. Early on both heads are still inaccurate, so forcing them to
    agree would only make them agree on wrong answers; the consistency term is
    phased in as they improve. `current_epoch` may be fractional, so the weight
    advances every iteration instead of jumping once per epoch.
    """
    if max_epochs <= 0:
        return max_weight
    t = min(current_epoch, max_epochs)
    return float(max_weight * math.exp(-5.0 * (1.0 - t / max_epochs) ** 2))


class DualTaskConsistencyLoss(nn.Module):
    """L_DTC = L_main + lambda1 * L_grad + lambda2 * L_interact   (Eq. 4)."""

    def __init__(self, lambda1: float = 0.3, lambda2: float = 1.0):
        """
        Args:
            lambda1: Weight of the gradient-consistency term (0.3, best value in paper Fig. 7).
            lambda2: Weight of the interaction term (1.0, paper Section 4.6).
        """
        super().__init__()
        self.lambda1 = lambda1
        self.lambda2 = lambda2

    def forward(
        self, f1_prob: torch.Tensor, f2_lsf: torch.Tensor, f2_trans: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            f1_prob: Segmentation probabilities sigmoid(f1(x)), (B, 1, H, W).
            f2_lsf: Predicted level set f2(x), (B, 1, H, W), negative inside a lesion.
            f2_trans: T^{-1}(f2(x)), the level set as a probability map, (B, 1, H, W).

        Returns:
            (L_DTC, {"l_main", "l_grad", "l_interact"} as floats for logging).
        """
        # L_main (Eq. 5): the two probability maps should be equal pixel by pixel.
        l_main = F.mse_loss(f1_prob, f2_trans)

        # L_grad (Eq. 6): ... and have their edges in the same place.
        f1_gx, f1_gy = sobel_gradients(f1_prob)
        t_gx, t_gy = sobel_gradients(f2_trans)
        l_grad = F.mse_loss(f1_gx, t_gx) + F.mse_loss(f1_gy, t_gy)

        # L_interact (Eq. 7, written as ||f1 . f2||): penalise pixels where the heads
        # contradict each other. Two kinds of contradiction:
        #   false positive: f1 says lesion (high prob) where f2 says outside (f2 > 0)
        #   false negative: f1 says background where f2 says inside (f2 < 0)
        # Each kind is averaged over its own region (outside / inside), otherwise the
        # background (over 99 % of pixels) would drown out the lesion term.
        f2 = f2_lsf.clamp(-1.0, 1.0)
        outside = (f2 > 0.0).float()
        inside = (f2 < 0.0).float()
        conflict_fp = f1_prob * torch.clamp(f2, min=0.0)
        conflict_fn = (1.0 - f1_prob) * torch.clamp(-f2, min=0.0)

        loss_fp = conflict_fp.sum() / outside.sum().clamp(min=1.0)
        if inside.sum() > 0:
            loss_fn = conflict_fn.sum() / inside.sum()
            l_interact = 0.5 * loss_fp + 0.5 * loss_fn
        else:  # no pixel predicted inside a lesion: only the false-positive term exists
            l_interact = loss_fp

        l_dtc = l_main + self.lambda1 * l_grad + self.lambda2 * l_interact
        breakdown = {"l_main": l_main.item(), "l_grad": l_grad.item(), "l_interact": l_interact.item()}
        return l_dtc, breakdown


class DTCRTotalLoss(nn.Module):
    """L_total = L_seg + L_LSF + lambda_d(t) * L_DTC   (Eq. 10).

    Supervised terms (L_seg, L_LSF) use only labelled samples; L_DTC uses every
    sample, labelled or not.
    """

    def __init__(
        self,
        lambda1: float = 0.3,
        lambda2: float = 1.0,
        beta: float = 0.5,
        bce_weight: float = 0.0,
        dice_weight: float = 1.0,
        pos_weight: float = 1.0,
        consistency_weight: float = 1.0,
        dice_mode: str = "hybrid",
    ):
        """
        Args:
            lambda1, lambda2: L_DTC term weights (see `DualTaskConsistencyLoss`).
            beta: Gradient-term weight of L_LSF.
            bce_weight, dice_weight, pos_weight, dice_mode: L_seg settings (see `SupervisedSegLoss`).
            consistency_weight: Final value of the lambda_d(t) ramp (1.0 = paper).
        """
        super().__init__()
        self.consistency_weight = consistency_weight
        self.seg_criterion = SupervisedSegLoss(
            bce_weight=bce_weight, dice_weight=dice_weight, pos_weight=pos_weight, dice_mode=dice_mode
        )
        self.lsf_criterion = SupervisedLSFLoss(beta=beta)
        self.dtc_criterion = DualTaskConsistencyLoss(lambda1=lambda1, lambda2=lambda2)

    def forward(
        self,
        f1_logits: torch.Tensor,
        f2_lsf: torch.Tensor,
        f2_trans: torch.Tensor,
        target_mask: torch.Tensor,
        target_lsf: torch.Tensor,
        is_labeled_mask: torch.Tensor,
        epoch: float,
        max_epochs: int,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            f1_logits, f2_lsf, f2_trans: The three model outputs, each (B, 1, H, W).
            target_mask: Ground-truth mask y, (B, 1, H, W).
            target_lsf: Ground-truth level set T(y), (B, 1, H, W).
            is_labeled_mask: (B,) bool, which samples may use their ground truth.
            epoch: Current (fractional) epoch, drives the lambda_d(t) ramp.
            max_epochs: Total epochs of the run.

        Returns:
            (total loss for backward(), dict of every term as floats for logging).
        """
        f1_prob = torch.sigmoid(f1_logits)

        if torch.any(is_labeled_mask):
            l_seg = self.seg_criterion(f1_logits[is_labeled_mask], target_mask[is_labeled_mask])
            l_lsf = self.lsf_criterion(f2_lsf[is_labeled_mask], target_lsf[is_labeled_mask])
        else:
            l_seg = torch.zeros((), device=f1_logits.device)
            l_lsf = torch.zeros((), device=f1_logits.device)

        l_dtc, dtc_terms = self.dtc_criterion(f1_prob, f2_lsf, f2_trans)
        lambda_d = get_dynamic_consistency_weight(epoch, max_epochs, max_weight=self.consistency_weight)
        total_loss = l_seg + l_lsf + lambda_d * l_dtc

        metrics = {
            "loss_total": total_loss.item(),
            "loss_seg": l_seg.item(),
            "loss_lsf": l_lsf.item(),
            "loss_dtc": l_dtc.item(),
            "lambda_d": lambda_d,
            **dtc_terms,
        }
        return total_loss, metrics
