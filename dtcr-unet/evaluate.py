"""Evaluate one trained checkpoint on the TEST patients.

Reports three views of the same predictions:
    1. Patient level (the paper's Table 2 protocol, our headline number): all
       slices of a patient form one volume; Dice per patient, then mean +/- std.
    2. Lesion slices only: per-slice metrics on slices that contain lesion.
    3. All slices: per-slice metrics including lesion-free context slices.

The threshold and TTA setting default to the values stored in the checkpoint,
which were chosen on the validation set (train.py), so the test set is used once.

Writes test_metrics.json and, optionally, comparison figures and predicted masks.

Usage:
    python evaluate.py --checkpoint checkpoints/best_model.pth --data data/processed --out outputs/evaluation
"""

import argparse
import json
import os
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")   # write figures to files; no display needed (servers, Kaggle)
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from data.datasets import get_dataloaders
from utils import compute_binary_metrics, confusion_metrics, load_model_from_checkpoint, predict_probs


def summarise(values: List[float]) -> Dict[str, float]:
    return {"mean": float(np.mean(values)), "std": float(np.std(values)), "median": float(np.median(values))}


def save_comparison(path: str, image: np.ndarray, mask: np.ndarray, prob: np.ndarray, lsf_prob: np.ndarray,
                    threshold: float, dice: float) -> None:
    """Four panels: CT slice, ground truth, prediction, and the level-set head's probability map."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    panels = [
        ("CT slice", None, None),
        ("Ground truth", mask, "Reds"),
        (f"Prediction (Dice {dice:.1f}%)", prob > threshold, "Greens"),
    ]
    for ax, (title, overlay, cmap) in zip(axes, panels):
        ax.imshow(image, cmap="gray")
        if overlay is not None:
            ax.imshow(overlay, cmap=cmap, alpha=0.4)
        ax.set_title(title)
    axes[3].imshow(lsf_prob, cmap="jet", vmin=0.0, vmax=1.0)
    axes[3].set_title("Task 2: T^-1(level set)")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def evaluate_checkpoint(
    checkpoint_path: str,
    data_dir: str,
    output_dir: str = "outputs/evaluation",
    batch_size: int = 16,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    save_visualizations: int = 10,
    threshold: Optional[float] = None,
    fuse_dual_task: bool = False,
    save_predictions: bool = False,
    num_stages: Optional[int] = None,
    tta: Optional[bool] = None,
) -> Dict:
    """Evaluate a checkpoint on the test split and write test_metrics.json.

    Args:
        checkpoint_path: .pth file written by train.py.
        data_dir: Preprocessed data directory.
        output_dir: Where results are written.
        batch_size: Test batch size.
        device: "cuda" or "cpu".
        save_visualizations: Number of comparison figures (lesion slices) to save.
        threshold: Binarisation threshold; None = the one stored in the checkpoint (0.5 if none).
        fuse_dual_task: Average both heads instead of the segmentation head alone.
        save_predictions: Also save every binary predicted mask as .npy.
        num_stages: Paper-network depth override for very old checkpoints.
        tta: Flip test-time augmentation; None = the checkpoint's setting.
    """
    dev = torch.device(device)
    comparisons_dir = os.path.join(output_dir, "comparisons")
    preds_dir = os.path.join(output_dir, "predictions")
    os.makedirs(comparisons_dir, exist_ok=True)
    if save_predictions:
        os.makedirs(preds_dir, exist_ok=True)

    print(f"Loading checkpoint from: {checkpoint_path}")
    model, checkpoint = load_model_from_checkpoint(checkpoint_path, dev, num_stages=num_stages)
    cfg = checkpoint.get("config", {})
    if threshold is None:
        threshold = float(checkpoint.get("best_threshold", 0.5))
    if tta is None:
        tta = bool(checkpoint.get("tta", False))
    print(f"Model: {cfg.get('arch', 'dtcr')} | input channels {cfg.get('in_channels', 1)} | "
          f"epoch {checkpoint.get('epoch', '?')}")
    print(f"Evaluation settings: Threshold={threshold} | TTA={tta} | Dual-Task Fusion={fuse_dual_task}")

    # Test images are resized to the size the model was trained at.
    _, _, test_loader = get_dataloaders(data_dir=data_dir, batch_size=batch_size, image_size=cfg.get("image_size"))
    print(f"Test samples: {len(test_loader.dataset)}")

    slice_metrics, lesion_slice_metrics = [], []
    patient_counts: Dict[str, np.ndarray] = {}   # patient -> summed [tp, fp, fn, tn]
    patient_slices: Dict[str, int] = {}
    patient_dataset: Dict[str, str] = {}
    saved_vis = 0

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing"):
            images = batch["image"].to(dev)
            (_, _, f2_trans), probs_t = predict_probs(model, images, tta=tta, fuse=fuse_dual_task)
            probs = probs_t.cpu().numpy()[:, 0]
            masks = batch["mask"].numpy()[:, 0]
            lsf_probs = f2_trans.float().cpu().numpy()[:, 0]
            images_np = images.float().cpu().numpy()
            centre = images_np.shape[1] // 2   # centre channel = the slice itself (2.5D input)

            for i in range(len(probs)):
                m = compute_binary_metrics(probs[i], masks[i], threshold=threshold)
                slice_metrics.append(m)
                has_lesion = masks[i].sum() > 0
                if has_lesion:
                    lesion_slice_metrics.append(m)

                pred, gt = probs[i] > threshold, masks[i] > 0.5
                counts = np.array([(pred & gt).sum(), (pred & ~gt).sum(), (~pred & gt).sum(), (~pred & ~gt).sum()],
                                  dtype=np.float64)
                pid = batch["patient_id"][i]
                patient_counts[pid] = patient_counts.get(pid, np.zeros(4)) + counts
                patient_slices[pid] = patient_slices.get(pid, 0) + 1
                patient_dataset[pid] = batch["dataset"][i]

                if save_predictions:
                    np.save(os.path.join(preds_dir, f"{batch['stem'][i][:-4]}_pred.npy"), pred.astype(np.uint8))
                if saved_vis < save_visualizations and has_lesion:
                    saved_vis += 1
                    save_comparison(os.path.join(comparisons_dir, f"test_sample_{saved_vis}.png"),
                                    images_np[i, centre], masks[i], probs[i], lsf_probs[i], threshold, m["dice"])

    # ---- 1. Patient level (paper protocol)
    patient_metrics = []
    for pid, counts in patient_counts.items():
        pm = confusion_metrics(*counts)
        pm["f1"] = pm["dice"]   # on binary masks F1 and Dice are the same quantity
        patient_metrics.append({"patient_id": pid, "dataset": patient_dataset[pid], **pm,
                                "num_slices": patient_slices[pid]})
    vol_summary = {k: summarise([pm[k] for pm in patient_metrics])
                   for k in ("dice", "sensitivity", "specificity", "accuracy", "f1")}
    dataset_summary = {}
    for ds in sorted(set(patient_dataset.values())):
        vals = [pm["dice"] for pm in patient_metrics if pm["dataset"] == ds]
        dataset_summary[ds] = {"dice_mean": float(np.mean(vals)), "dice_std": float(np.std(vals)), "patients": len(vals)}

    # ---- 2./3. Slice level
    slice_summary = {k: summarise([m[k] for m in slice_metrics]) for k in slice_metrics[0]}
    lesion_summary = ({k: summarise([m[k] for m in lesion_slice_metrics]) for k in lesion_slice_metrics[0]}
                      if lesion_slice_metrics else {})

    results = {
        "threshold": threshold,
        "tta": tta,
        "patient_level_by_dataset": dataset_summary,
        "slice_level_all": slice_summary,
        "slice_level_lesion_only": lesion_summary,
        "patient_level_3d": vol_summary,
        "patient_breakdown": patient_metrics,
        "total_test_slices": len(slice_metrics),
        "total_lesion_slices": len(lesion_slice_metrics),
        "total_patients": len(patient_metrics),
    }

    def print_block(title: str, summary: Dict, unit: str = "") -> None:
        print("\n" + "=" * 60 + f"\n      {title}\n" + "=" * 60)
        for k, v in summary.items():
            print(f"  {k.upper():<15}: {v['mean']:.2f}{unit} +- {v['std']:.2f}{unit}")

    print_block("PATIENT-LEVEL 3D EVALUATION (Paper Protocol Table 2)", vol_summary, "%")
    print(f"  Patients       : {len(patient_metrics)}")
    for ds, v in dataset_summary.items():
        print(f"  Dice [{ds}]: {v['dice_mean']:.2f}% +- {v['dice_std']:.2f}% ({v['patients']} patients)")
    if lesion_summary:
        print_block("LESION-ONLY SLICE EVALUATION (Excl. Empty Slices)", lesion_summary)
    print_block("RAW 2D SLICE EVALUATION (All Slices)", slice_summary)
    print("=" * 60)

    with open(os.path.join(output_dir, "test_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


def main():
    p = argparse.ArgumentParser(description="Evaluate a DTCR-U-Net checkpoint on the test split")
    p.add_argument("--checkpoint", required=True, help="Path to .pth checkpoint")
    p.add_argument("--data", default="data/processed", help="Preprocessed dataset directory")
    p.add_argument("--out", default="outputs/evaluation", help="Output directory")
    p.add_argument("--batch-size", type=int, default=16, help="Batch size")
    p.add_argument("--threshold", type=float, default=None, help="Binarisation threshold (default: chosen on validation, from the checkpoint)")
    p.add_argument("--tta", dest="tta", action="store_true", default=None, help="Force flip test-time augmentation on")
    p.add_argument("--no-tta", dest="tta", action="store_false", help="Force test-time augmentation off")
    p.add_argument("--fuse-dual-task", action="store_true", help="Average the segmentation head and T^-1(level set)")
    p.add_argument("--save-vis", type=int, default=20, help="Number of comparison figures to save (0 = none)")
    p.add_argument("--save-predictions", action="store_true", help="Save binary predicted masks as .npy")
    p.add_argument("--num-stages", type=int, default=None, help="Paper-network depth override (default: auto)")
    args = p.parse_args()

    evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        data_dir=args.data,
        output_dir=args.out,
        batch_size=args.batch_size,
        save_visualizations=args.save_vis,
        threshold=args.threshold,
        fuse_dual_task=args.fuse_dual_task,
        save_predictions=args.save_predictions,
        num_stages=args.num_stages,
        tta=args.tta,
    )


if __name__ == "__main__":
    main()
