"""Supervised loss for Task 1, the segmentation head (paper Eq. 8, extended).

The paper trains the segmentation head with Soft Dice only. Our pipeline uses
Dice + binary cross-entropy (BCE), the standard compound loss for medical
segmentation (e.g. nnU-Net):

* Dice measures overlap, so it is insensitive to the huge number of
  background pixels (lesion is well under 1 % of a CT slice).
* BCE gives every pixel a well-behaved gradient, which stabilises early
  training when Dice is still close to zero.

`bce_weight = 0` gives back the paper's pure Dice loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Soft Dice loss, 1 - (2|P.T| + s) / (|P| + |T| + s), with three ways to pool a batch."""

    MODES = ("batch", "slice", "hybrid")

    def __init__(self, smooth: float = 1.0, mode: str = "hybrid"):
        """
        Args:
            smooth: Additive constant s; avoids 0/0 and makes an empty prediction
                on an empty slice score a perfect Dice of 1.
            mode: How the Dice of a batch is computed.
                "batch": all pixels of the batch pooled into one ratio. Robust on
                    lesion-free slices, but a lesion counts in proportion to its
                    pixel count, so a 20 px nodule next to a 3000 px consolidation
                    barely matters.
                "slice": one Dice per slice, then averaged. Every lesion counts
                    equally, but on a lesion-free slice a few false-positive pixels
                    already cost a full point of loss.
                "hybrid" (used): the mean of "batch" (all slices) and "slice"
                    (lesion slices only). Small lesions get their own term while
                    false positives on empty slices are still priced by area.
        """
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}, got {mode!r}")
        self.smooth = smooth
        self.mode = mode

    def _dice(self, p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Row-wise soft Dice of flattened (N, pixels) probability and target tensors."""
        intersection = (p * t).sum(dim=1)
        cardinality = p.sum(dim=1) + t.sum(dim=1)
        return (2.0 * intersection + self.smooth) / (cardinality + self.smooth)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: Predicted probabilities, (B, 1, H, W).
            target: Binary ground-truth mask, (B, 1, H, W).
        """
        p = torch.clamp(pred.float(), 0.0, 1.0).reshape(pred.size(0), -1)
        t = target.float().reshape(target.size(0), -1)

        batch_loss = 1.0 - self._dice(p.reshape(1, -1), t.reshape(1, -1)).mean()
        if self.mode == "batch":
            return batch_loss
        if self.mode == "slice":
            return (1.0 - self._dice(p, t)).mean()

        has_lesion = t.sum(dim=1) > 0
        if not has_lesion.any():
            return batch_loss
        slice_loss = (1.0 - self._dice(p[has_lesion], t[has_lesion])).mean()
        return 0.5 * (batch_loss + slice_loss)


class SupervisedSegLoss(nn.Module):
    """L_seg = dice_weight * Dice + bce_weight * BCE, computed from the head's logits."""

    def __init__(
        self,
        bce_weight: float = 0.0,
        dice_weight: float = 1.0,
        smooth: float = 1.0,
        pos_weight: float = 1.0,
        dice_mode: str = "hybrid",
    ):
        """
        Args:
            bce_weight: Weight of the BCE term (1.0 in our runs; 0.0 = paper's pure Dice).
            dice_weight: Weight of the Dice term.
            smooth: Dice smoothing constant.
            pos_weight: Extra BCE weight on lesion pixels (1.0 = plain BCE, used in our runs).
            dice_mode: Dice pooling mode, see `DiceLoss`.
        """
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.pos_weight = pos_weight
        self.dice_loss = DiceLoss(smooth=smooth, mode=dice_mode)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: Raw (pre-sigmoid) output of the segmentation head f1, (B, 1, H, W).
            target: Binary ground-truth mask, (B, 1, H, W).
        """
        loss = self.dice_weight * self.dice_loss(torch.sigmoid(logits), target)
        if self.bce_weight > 0:
            # The *_with_logits form fuses sigmoid and log for numerical stability.
            pos_weight = None
            if self.pos_weight != 1.0:
                pos_weight = torch.tensor([self.pos_weight], device=logits.device, dtype=logits.dtype)
            bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)
            loss = loss + self.bce_weight * bce
        return loss
