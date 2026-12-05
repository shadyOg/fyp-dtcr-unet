"""Shared helpers: evaluation metrics, prediction with test-time augmentation,
threshold selection, and checkpoint loading / saving.
"""

import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from scipy.spatial.distance import directed_hausdorff

from models import build_model

# Binarisation thresholds swept on the validation set: 0.10, 0.15, ..., 0.90.
SWEEP_THRESHOLDS: Tuple[float, ...] = tuple(round(0.10 + 0.05 * i, 2) for i in range(17))


def confusion_metrics(tp: float, fp: float, fn: float, tn: float) -> Dict[str, float]:
    """Dice, sensitivity, specificity and accuracy (in %) from confusion counts (paper Sec. 4.3).

    Dice        = 2TP / (2TP + FP + FN)   overlap between prediction and ground truth
    Sensitivity = TP / (TP + FN)          share of lesion pixels found
    Specificity = TN / (TN + FP)          share of background pixels left alone
    Accuracy    = (TP + TN) / all pixels

    Denominators are floored at 1, so an empty case gives 0 instead of a division error.
    """
    return {
        "dice": 100.0 * 2 * tp / max(2 * tp + fp + fn, 1.0),
        "sensitivity": 100.0 * tp / max(tp + fn, 1.0),
        "specificity": 100.0 * tn / max(tn + fp, 1.0),
        "accuracy": 100.0 * (tp + tn) / max(tp + tn + fp + fn, 1.0),
    }


def compute_binary_metrics(
    pred_mask: np.ndarray,
    true_mask: np.ndarray,
    threshold: float = 0.5,
    compute_hd: bool = False,
) -> Dict[str, float]:
    """Per-slice metrics (paper Sec. 4.3): Dice, SE, SP, accuracy, F1 and Hausdorff distance.

    Empty slices get special values: nothing predicted on a lesion-free slice is
    a perfect result (Dice 1), anything predicted there is a false alarm (Dice 0).

    Args:
        pred_mask: Probability map (H, W) in [0, 1].
        true_mask: Ground-truth mask (H, W).
        threshold: Probability above which a pixel counts as lesion.
        compute_hd: Also compute the (slow) Hausdorff distance, in pixels.
    """
    pred_mask = np.nan_to_num(pred_mask, nan=0.0, posinf=1.0, neginf=0.0)
    p = pred_mask > threshold
    t = true_mask > 0.5
    tp = float(np.logical_and(p, t).sum())
    tn = float(np.logical_and(~p, ~t).sum())
    fp = float(np.logical_and(p, ~t).sum())
    fn = float(np.logical_and(~p, t).sum())
    image_diagonal = float(np.hypot(*pred_mask.shape))   # worst possible Hausdorff distance

    if not t.any() and not p.any():          # correct "no lesion"
        return {"dice": 100.0, "sensitivity": 100.0, "specificity": 100.0, "accuracy": 100.0,
                "f1": 100.0, "hd": 0.0}

    m = confusion_metrics(tp, fp, fn, tn)
    if not t.any():                          # false alarm on a lesion-free slice
        m["sensitivity"] = 100.0             # no lesion to miss
    precision = tp / max(tp + fp, 1.0)
    recall = tp / max(tp + fn, 1.0)
    m["f1"] = 100.0 * 2 * precision * recall / max(precision + recall, 1e-8)

    if not compute_hd:
        m["hd"] = 0.0
    elif t.any() and p.any():
        p_pts, t_pts = np.argwhere(p), np.argwhere(t)
        m["hd"] = float(max(directed_hausdorff(p_pts, t_pts)[0], directed_hausdorff(t_pts, p_pts)[0]))
    else:                                    # one side empty: distance undefined, use the maximum
        m["hd"] = image_diagonal
    return m


def predict_probs(model: torch.nn.Module, images: torch.Tensor, tta: bool = False, fuse: bool = False):
    """Run the model and return its raw outputs and the lesion probability map.

    Args:
        model: A DTCR network (returns f1_logits, f2_lsf, f2_trans).
        images: (B, C, H, W) batch.
        tta: Test-time augmentation: also predict on the left-right mirrored
            image, mirror that prediction back and average the two. Lungs are
            roughly symmetric, so this is a free, standard accuracy gain.
        fuse: Average the segmentation head with T^{-1}(f2) of the level-set
            head instead of using the segmentation head alone (off in our runs).

    Returns:
        ((f1_logits, f2_lsf, f2_trans) of the plain forward pass,
         lesion probabilities (B, 1, H, W) as float32).
    """
    outputs = model(images)
    f1_logits, _, f2_trans = outputs
    seg = torch.sigmoid(f1_logits.float())
    lsf = f2_trans.float()
    if tta:
        flipped_logits, _, flipped_trans = model(torch.flip(images, dims=[3]))
        seg = 0.5 * (seg + torch.flip(torch.sigmoid(flipped_logits.float()), dims=[3]))
        lsf = 0.5 * (lsf + torch.flip(flipped_trans.float(), dims=[3]))
    probs = 0.5 * (seg + lsf) if fuse else seg
    return outputs, probs


def choose_threshold(dice_by_threshold: Dict[str, float], low: float = 0.3, high: float = 0.7,
                     default: float = 0.5, min_gain: float = 0.5) -> str:
    """Pick the binarisation threshold from a validation sweep {"0.50": dice, ...}.

    With only ~30 validation patients the sweep is noisy, so the choice is
    conservative: only thresholds in [low, high] are considered, and the
    default 0.5 is kept unless another value beats it by more than `min_gain`
    Dice points. Test data is never used for this choice.

    Returns:
        The chosen threshold as its dictionary key, e.g. "0.45".
    """
    candidates = {t: d for t, d in dice_by_threshold.items() if low - 1e-9 <= float(t) <= high + 1e-9}
    if not candidates:
        return max(dice_by_threshold, key=dice_by_threshold.get)
    default_key = min(candidates, key=lambda t: abs(float(t) - default))
    best_key = max(candidates, key=candidates.get)
    return best_key if candidates[best_key] > candidates[default_key] + min_gain else default_key


def load_model_from_checkpoint(checkpoint_path: str, device: torch.device, num_stages: Optional[int] = None):
    """Rebuild the network a checkpoint was trained with (from its saved config) and load its weights.

    Args:
        checkpoint_path: A .pth file written by train.py.
        device: Device to put the model on.
        num_stages: Override for very old checkpoints without a config entry
            (default: detected from the weights).

    Returns:
        (model in eval mode, the checkpoint dict).
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get("model_state", checkpoint.get("model_state_dict", checkpoint))
    cfg = checkpoint.get("config") if isinstance(checkpoint.get("config"), dict) else {}
    if num_stages is None:
        num_stages = cfg.get("num_stages", 5 if any("down4" in k for k in state_dict) else 4)
    model = build_model(
        cfg.get("arch", "dtcr"),
        in_channels=cfg.get("in_channels", 1),
        n_classes=cfg.get("n_classes", 1),
        pretrained=False,  # the weights come from the checkpoint
        base_c=cfg.get("base_channels", 64),
        num_stages=num_stages,
        bilinear=cfg.get("bilinear", False),
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, checkpoint


def save_checkpoint(state: dict, is_best: bool, checkpoint_dir: str = "checkpoints",
                    filename: str = "last_model.pth") -> None:
    """Write `state` to checkpoint_dir/filename, and also to best_model.pth when `is_best`."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    torch.save(state, os.path.join(checkpoint_dir, filename))
    if is_best:
        torch.save(state, os.path.join(checkpoint_dir, "best_model.pth"))
