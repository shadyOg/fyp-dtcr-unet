"""Train a DTCR network and pick its checkpoints and threshold on the validation set.

One epoch = one pass over the training slices:
    forward pass  ->  L_total = L_seg + L_LSF + lambda_d(t) * L_DTC  ->  backward  ->  AdamW step
then a validation pass that computes the patient-level Dice.

Training techniques used (all standard):
    * AdamW optimiser; 5-epoch linear warm-up, then cosine decay of the learning rate.
    * Smaller learning rate (x0.1) for the ImageNet-pretrained encoder (fine-tuning).
    * Mixed precision (float16 on GPU) with a gradient scaler; gradient clipping at norm 1.
    * Gradient accumulation: batch x accumulation steps = effective batch 32 (paper's batch size).
    * Exponential moving average (EMA) of the weights, used for validation and checkpoints.

Checkpoints written to --checkpoints:
    best_model.pth       lowest validation loss (the paper's selection rule, Sec. 4.1)
    best_dice_model.pth  highest validation patient Dice
    last_model.pth       the final epoch
After training, each "best" checkpoint gets a binarisation threshold chosen on validation.

Usage:
    python train.py --data data/processed --arch dtcr_resnet34 --labeled-ratio 1.0 --image-size 512 ...
"""

import argparse
import json
import os
import random
import time
from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from tqdm import tqdm

from config import DTCRConfig
from data.datasets import get_dataloaders
from losses.dtc_loss import DTCRTotalLoss
from models import ARCHITECTURES, build_model
from models.dtcr_resnet import PRETRAINED_PREFIXES
from utils import SWEEP_THRESHOLDS, choose_threshold, confusion_metrics, load_model_from_checkpoint
from utils import predict_probs, save_checkpoint

LOSS_KEYS = ("loss_total", "loss_seg", "loss_lsf", "loss_dtc", "l_main", "l_grad", "l_interact")
WARMUP_EPOCHS = 5          # linear learning-rate warm-up before the cosine decay
GRAD_CLIP_NORM = 1.0       # maximum gradient norm


def set_seed(seed: int) -> None:
    """Seed every random number generator used (Python, NumPy, PyTorch CPU and GPU)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: "torch.amp.GradScaler",
    criterion: DTCRTotalLoss,
    device: torch.device,
    epoch: int,
    max_epochs: int,
    grad_accum_steps: int = 1,
    use_amp: bool = True,
    ema: Optional[AveragedModel] = None,
) -> dict:
    """Run one training epoch.

    The optimiser steps every `grad_accum_steps` batches (gradient accumulation),
    and the EMA copy of the weights is updated after every optimiser step.
    A batch whose loss or gradient is not finite (NaN / inf) is skipped instead
    of corrupting the weights.

    Returns:
        Average of every loss term over the epoch, the final lambda_d, and counters.
    """
    model.train()
    running = {k: 0.0 for k in LOSS_KEYS}
    total_batches = len(loader)
    counted_batches = optimizer_steps = skipped_batches = 0
    lambda_d = 0.0
    amp_on = use_amp and device.type == "cuda"

    optimizer.zero_grad(set_to_none=True)
    pbar = tqdm(loader, desc=f"Epoch {epoch + 1}/{max_epochs} [Train]", leave=False)

    for step, batch in enumerate(pbar):
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        level_sets = batch["level_set"].to(device, non_blocking=True)
        is_labeled = batch["is_labeled"].to(device, non_blocking=True)

        # Forward pass and loss, in float16 where safe (autocast)
        with torch.amp.autocast(device_type=device.type, enabled=amp_on):
            f1_logits, f2_lsf, f2_trans = model(images)
            loss, loss_dict = criterion(
                f1_logits=f1_logits,
                f2_lsf=f2_lsf,
                f2_trans=f2_trans,
                target_mask=masks,
                target_lsf=level_sets,
                is_labeled_mask=is_labeled,
                epoch=epoch + step / max(total_batches, 1),   # fractional epoch: lambda_d ramps every step
                max_epochs=max_epochs,
            )

        if not torch.isfinite(loss):
            optimizer.zero_grad(set_to_none=True)
            skipped_batches += 1
            continue

        # Backward pass. The scaler multiplies the loss so small float16 gradients do not
        # round to zero; unscale_ divides it out again before clipping.
        scaler.scale(loss / grad_accum_steps).backward()
        is_update_step = (step + 1) % grad_accum_steps == 0 or (step + 1) == total_batches
        if is_update_step:
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_NORM)
            if torch.isfinite(grad_norm):
                scaler.step(optimizer)
                optimizer_steps += 1
                if ema is not None:
                    ema.update_parameters(model)
            else:
                skipped_batches += 1
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        for k in LOSS_KEYS:
            running[k] += loss_dict[k]
        counted_batches += 1
        lambda_d = loss_dict["lambda_d"]
        pbar.set_postfix({k: f"{loss_dict['loss_' + k.lower()]:.4f}" for k in ("Total", "Seg", "LSF", "DTC")})

    # Safety net for mixed precision: if most batches overflowed the scaler can shrink its
    # scale towards zero and never recover within the run, so start it afresh.
    if amp_on:
        skip_ratio = skipped_batches / max(total_batches, 1)
        if skip_ratio > 0.5 or scaler.get_scale() < 1.0:
            print(f"  [GradScaler reset] scale={scaler.get_scale():.1f}, skipped {skipped_batches}/{total_batches}")
            scaler.update(new_scale=65536.0)

    avg = {k.replace("loss_", ""): v / max(counted_batches, 1) for k, v in running.items()}
    avg["lambda_d"] = lambda_d
    avg["_optimizer_steps"] = optimizer_steps
    avg["_skipped_batches"] = skipped_batches
    return avg


@torch.no_grad()
def evaluate_dataset(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    criterion: Optional[torch.nn.Module] = None,
    use_amp: bool = True,
    fuse_val: bool = False,
    threshold: float = 0.50,
    tta: bool = False,
    thresholds: Sequence[float] = SWEEP_THRESHOLDS,
) -> dict:
    """Evaluate a model on a validation or test loader.

    Headline metric `dice` is the PATIENT-LEVEL Dice, the paper's protocol
    (Table 2): the confusion counts (TP, FP, FN, TN) of all slices of a patient
    are summed into one volume, Dice is computed per patient, then averaged over
    patients (`dice_std` is the spread across patients).

    Other outputs:
        dice_<dataset>      patient Dice per source dataset (mosmed, lidc)
        global_dice         Dice of all pixels of all patients pooled together
        lesion_dice         mean per-slice Dice over lesion slices (stricter, lower)
        dice_by_threshold   patient Dice at every threshold in `thresholds`,
                            used to choose the threshold on validation data
        val_*               validation losses (only when `criterion` is given)
        task_agreement      Dice between the two heads' binarised predictions
        mean_fg/bg_prob     mean predicted probability on lesion / background pixels
    """
    model.eval()
    amp_on = use_amp and device.type == "cuda"

    patient_counts: Dict[str, np.ndarray] = {}   # patient -> [tp, fp, fn, tn] at `threshold`
    sweep_counts: Dict[str, np.ndarray] = {}     # patient -> (n_thresholds, 4)
    patient_dataset: Dict[str, str] = {}
    slice_dices = []
    loss_sums = {k: 0.0 for k in ("loss_total", "loss_seg", "loss_lsf", "loss_dtc")}
    n_samples = 0
    fg_prob_sum = fg_pixels = bg_prob_sum = bg_pixels = 0.0
    agree_intersection = agree_cardinality = 0.0

    def confusion(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Per-sample [tp, fp, fn, tn] of boolean (B, 1, H, W) maps -> (B, 4)."""
        dims = (1, 2, 3)
        return torch.stack([(pred & target).sum(dims), (pred & ~target).sum(dims),
                            (~pred & target).sum(dims), (~pred & ~target).sum(dims)], dim=1).double()

    for batch in tqdm(loader, desc="[Evaluating]", leave=False):
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        bsz = images.size(0)

        with torch.amp.autocast(device_type=device.type, enabled=amp_on):
            (f1_logits, f2_lsf, f2_trans), probs = predict_probs(model, images, tta=tta, fuse=fuse_val)
            if criterion is not None:
                _, loss_dict = criterion(
                    f1_logits=f1_logits, f2_lsf=f2_lsf, f2_trans=f2_trans,
                    target_mask=masks,
                    target_lsf=batch["level_set"].to(device, non_blocking=True),
                    is_labeled_mask=batch["is_labeled"].to(device, non_blocking=True),
                    epoch=1, max_epochs=1,   # full consistency weight, so epochs are comparable
                )
                for k in loss_sums:
                    loss_sums[k] += loss_dict[k] * bsz
        n_samples += bsz

        target = masks > 0.5
        pred = probs > threshold
        counts = confusion(pred, target)
        sweep = torch.stack([confusion(probs > t, target) for t in thresholds], dim=1)   # (B, n_t, 4)

        tp, fp, fn = counts[:, 0], counts[:, 1], counts[:, 2]
        has_lesion = (tp + fn) > 0
        slice_dices.extend((2 * tp / (2 * tp + fp + fn).clamp(min=1.0))[has_lesion].cpu().tolist())

        f1_probs = torch.sigmoid(f1_logits.float())
        fg_prob_sum += f1_probs[target].sum().item()
        fg_pixels += target.sum().item()
        bg_prob_sum += f1_probs[~target].sum().item()
        bg_pixels += (~target).sum().item()

        # How well the two heads agree: a direct read-out of task consistency
        lsf_pred = f2_trans.float() > 0.5
        agree_intersection += (pred & lsf_pred).sum().item()
        agree_cardinality += pred.sum().item() + lsf_pred.sum().item()

        counts, sweep = counts.cpu().numpy(), sweep.cpu().numpy()
        for i, pid in enumerate(batch["patient_id"]):
            if pid not in patient_counts:
                patient_counts[pid] = np.zeros(4)
                sweep_counts[pid] = np.zeros((len(thresholds), 4))
                patient_dataset[pid] = batch["dataset"][i]
            patient_counts[pid] += counts[i]
            sweep_counts[pid] += sweep[i]

    # ---- Patient-level aggregation
    per_patient = {pid: confusion_metrics(*c) for pid, c in patient_counts.items()}
    metrics: Dict = {}
    for k in ("dice", "sensitivity", "specificity", "accuracy"):
        metrics[k] = float(np.mean([m[k] for m in per_patient.values()])) if per_patient else 0.0
    metrics["dice_std"] = float(np.std([m["dice"] for m in per_patient.values()])) if per_patient else 0.0
    metrics["num_patients"] = len(per_patient)

    for ds in sorted(set(patient_dataset.values())):
        vals = [per_patient[pid]["dice"] for pid, d in patient_dataset.items() if d == ds]
        metrics[f"dice_{ds}"] = float(np.mean(vals))
        metrics[f"patients_{ds}"] = len(vals)

    total = np.sum(list(patient_counts.values()), axis=0) if patient_counts else np.zeros(4)
    metrics["global_dice"] = confusion_metrics(*total)["dice"]
    metrics["dice_by_threshold"] = {
        f"{t:.2f}": float(np.mean([confusion_metrics(*c[j])["dice"] for c in sweep_counts.values()]))
        for j, t in enumerate(thresholds)
    } if sweep_counts else {}

    metrics["lesion_dice"] = 100.0 * float(np.mean(slice_dices)) if slice_dices else 0.0
    metrics["lesion_count"] = len(slice_dices)
    for name, key in (("val_loss", "loss_total"), ("val_seg", "loss_seg"), ("val_lsf", "loss_lsf"),
                      ("val_dtc", "loss_dtc")):
        metrics[name] = loss_sums[key] / max(n_samples, 1)
    metrics["mean_fg_prob"] = fg_prob_sum / max(fg_pixels, 1.0)
    metrics["mean_bg_prob"] = bg_prob_sum / max(bg_pixels, 1.0)
    metrics["task_agreement"] = 100.0 * 2 * agree_intersection / max(agree_cardinality, 1.0)
    return metrics


def build_optimizer(model: torch.nn.Module, cfg: DTCRConfig) -> optim.Optimizer:
    """AdamW with two parameter groups: pretrained encoder at lr * encoder_lr_mult, the rest at lr.

    The pretrained layers already hold useful ImageNet filters; a smaller learning
    rate adapts them to CT without destroying them (standard fine-tuning).
    """
    finetune = cfg.arch == "dtcr_resnet34" and cfg.pretrained
    encoder, rest = [], []
    for name, p in model.named_parameters():
        (encoder if finetune and name.startswith(PRETRAINED_PREFIXES) else rest).append(p)
    groups = [{"params": rest, "lr": cfg.lr}]
    if encoder:
        groups.append({"params": encoder, "lr": cfg.lr * cfg.encoder_lr_mult})
    return optim.AdamW(groups, lr=cfg.lr, weight_decay=cfg.weight_decay)


def build_scheduler(optimizer: optim.Optimizer, cfg: DTCRConfig):
    """Linear warm-up from 10 % of the learning rate over WARMUP_EPOCHS, then cosine decay to min_lr.

    Warm-up avoids large, destabilising updates while the new layers and the
    Adam statistics are still random; cosine decay then anneals smoothly.
    """
    warmup = min(WARMUP_EPOCHS, max(cfg.epochs - 1, 0))
    cosine = CosineAnnealingLR(optimizer, T_max=max(cfg.epochs - warmup, 1), eta_min=cfg.min_lr)
    if warmup == 0:
        return cosine
    linear = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup)
    return SequentialLR(optimizer, schedulers=[linear, cosine], milestones=[warmup])


def train(cfg: DTCRConfig, grad_accum_steps: int = 1, use_amp: bool = True, filter_empty_val: bool = False):
    """Full training run: data, model, loss, optimiser, epoch loop, checkpoints, threshold calibration."""
    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    print(f"Using device: {device} | AMP Mixed Precision: {use_amp} | input size: {cfg.image_size or 'as saved'}")

    # ---- 1. Data
    train_loader, val_loader, _ = get_dataloaders(
        data_dir=cfg.data_dir,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        labeled_ratio=cfg.labeled_ratio,
        seed=cfg.seed,
        filter_empty_val=filter_empty_val,
        image_size=cfg.image_size,
        balance_power=cfg.balance_power,
    )
    train_ds = train_loader.dataset
    cfg.image_size = int(train_ds[0]["image"].shape[-1])   # record the size actually used
    cfg.in_channels = train_ds.num_channels
    print(f"Data ready: {len(train_ds)} train slices, {len(val_loader.dataset)} val slices, "
          f"{len(train_loader)} iterations/epoch (batch {cfg.batch_size} x accum {grad_accum_steps}).")
    print(f"Labelled / unlabelled split (labeled ratio {cfg.labeled_ratio}):")
    for ds, s in sorted(train_ds.summary().items()):
        print(f"  {ds:<10} labeled: {s['labeled_patients']} patients / {s['labeled_slices']} slices | "
              f"unlabeled: {s['unlabeled_patients']} patients / {s['unlabeled_slices']} slices")

    # ---- 2. Model, loss, optimiser, schedule
    model = build_model(
        cfg.arch,
        in_channels=cfg.in_channels,
        n_classes=cfg.n_classes,
        pretrained=cfg.pretrained,
        base_c=cfg.base_channels,
        num_stages=cfg.num_stages,
        bilinear=cfg.bilinear,
    ).to(device)
    print(f"Model: {cfg.arch} | {cfg.in_channels} input channel(s) | "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters (paper Table 1: 18.65M)")

    criterion = DTCRTotalLoss(
        lambda1=cfg.lambda1,
        lambda2=cfg.lambda2,
        beta=cfg.beta,
        bce_weight=cfg.bce_weight,
        dice_weight=cfg.dice_weight,
        pos_weight=cfg.pos_weight,
        consistency_weight=cfg.consistency_weight,
        dice_mode=cfg.dice_mode,
    ).to(device)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    # With enabled=False (CPU or --no-amp) the scaler is a transparent no-op.
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")

    # ---- 3. Weight EMA: a running average of the weights (and BatchNorm statistics,
    # use_buffers=True). It is smoother than the raw weights, less affected by the
    # last noisy updates, and is the model that is validated and saved.
    ema = None
    if cfg.ema_decay > 0:
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(cfg.ema_decay), use_buffers=True)
        print(f"EMA of weights enabled (decay {cfg.ema_decay}); evaluation and checkpoints use the averaged model.")
    eval_model = ema.module if ema is not None else model

    # ---- 4. Epoch loop
    best_val_loss, best_val_dice, dice_at_best_loss = float("inf"), -1.0, 0.0
    history = []
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    os.makedirs(cfg.output_dir, exist_ok=True)
    history_path = os.path.join(cfg.output_dir, "training_history.json")
    print(f"\nStarting DTCR-U-Net training for {cfg.epochs} epochs...\n")

    for epoch in range(cfg.epochs):
        t0 = time.time()
        lr_now = optimizer.param_groups[0]["lr"]

        train_losses = train_one_epoch(
            model=model, loader=train_loader, optimizer=optimizer, scaler=scaler, criterion=criterion,
            device=device, epoch=epoch, max_epochs=cfg.epochs, grad_accum_steps=grad_accum_steps,
            use_amp=use_amp, ema=ema,
        )
        val_metrics = evaluate_dataset(
            model=eval_model, loader=val_loader, device=device, criterion=criterion, use_amp=use_amp,
            fuse_val=cfg.fuse_val, threshold=cfg.val_threshold, tta=cfg.tta,
        )
        scheduler.step()
        elapsed = time.time() - t0
        val_dice, val_loss = val_metrics["dice"], val_metrics["val_loss"]

        # Paper Sec. 4.1: keep the checkpoint with the lowest validation loss.
        is_best_loss = val_loss < best_val_loss
        if is_best_loss:
            best_val_loss, dice_at_best_loss = val_loss, val_dice
        # Also keep the one with the highest patient Dice, for comparison.
        is_best_dice = val_dice > best_val_dice
        if is_best_dice:
            best_val_dice = val_dice

        history.append({"epoch": epoch + 1, "train_losses": train_losses, "val_metrics": val_metrics,
                        "lr": lr_now, "time_sec": elapsed})
        with open(history_path, "w") as f:
            json.dump(history, f, indent=2)

        print_epoch(epoch, cfg.epochs, elapsed, lr_now, train_losses, val_metrics, is_best_loss, is_best_dice)

        state = {
            "epoch": epoch + 1,
            "model_state": eval_model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_val_dice": best_val_dice,
            "best_val_loss": best_val_loss,
            "val_metrics": val_metrics,
            "config": vars(cfg),
        }
        save_checkpoint(state=state, is_best=is_best_loss, checkpoint_dir=cfg.checkpoint_dir,
                        filename="last_model.pth")
        if is_best_dice:
            torch.save(state, os.path.join(cfg.checkpoint_dir, "best_dice_model.pth"))
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\nTraining complete. Lowest val loss {best_val_loss:.4f} (patient Dice {dice_at_best_loss:.2f}%, "
          f"saved as best_model.pth) | highest patient Dice {best_val_dice:.2f}% (best_dice_model.pth)")

    # ---- 5. Threshold calibration on validation data
    calibrate_thresholds(cfg, val_loader, device, use_amp)


def print_epoch(epoch: int, epochs: int, elapsed: float, lr: float, tr: dict, vm: dict,
                is_best_loss: bool, is_best_dice: bool) -> None:
    """One log line per epoch: training losses, validation losses and validation metrics."""
    per_ds = " ".join(f"{k[5:]}={v:.1f}" for k, v in sorted(vm.items())
                      if k.startswith("dice_") and isinstance(v, float) and k != "dice_std")
    flags = ("  [best loss]" if is_best_loss else "") + ("  [best dice]" if is_best_dice else "")
    skipped = f" | skipped {tr['_skipped_batches']}" if tr["_skipped_batches"] else ""
    print(
        f"Epoch {epoch + 1:02d}/{epochs} ({elapsed:.0f}s) lr {lr:.1e} lam_d {tr['lambda_d']:.3f} | "
        f"train {tr['total']:.4f} (seg {tr['seg']:.3f} lsf {tr['lsf']:.4f} dtc {tr['dtc']:.4f}: "
        f"main {tr['l_main']:.4f} grad {tr['l_grad']:.4f} int {tr['l_interact']:.4f}) | "
        f"val loss {vm['val_loss']:.4f} (seg {vm['val_seg']:.3f} lsf {vm['val_lsf']:.4f} dtc {vm['val_dtc']:.4f}) | "
        f"PATIENT DICE {vm['dice']:.2f}+-{vm['dice_std']:.1f} [{per_ds}] | "
        f"global {vm['global_dice']:.2f} slice {vm['lesion_dice']:.2f} | "
        f"SE {vm['sensitivity']:.1f} SP {vm['specificity']:.2f} Acc {vm['accuracy']:.2f} | "
        f"agree {vm['task_agreement']:.1f} p_fg {vm['mean_fg_prob']:.2f} p_bg {vm['mean_bg_prob']:.3f}"
        f"{skipped}{flags}"
    )


def calibrate_thresholds(cfg: DTCRConfig, val_loader, device: torch.device, use_amp: bool) -> None:
    """Choose each saved checkpoint's binarisation threshold on the VALIDATION set.

    The sweep uses the same TTA setting as testing; the chosen value
    (`utils.choose_threshold`) is stored in the checkpoint as `best_threshold`
    and used by evaluate.py by default. Test data is never involved.
    """
    for name in ("best_model", "best_dice_model"):
        path = os.path.join(cfg.checkpoint_dir, f"{name}.pth")
        if not os.path.exists(path):
            continue
        model, ckpt = load_model_from_checkpoint(path, device)
        m = evaluate_dataset(model, val_loader, device, use_amp=use_amp, fuse_val=cfg.fuse_val,
                             threshold=cfg.val_threshold, tta=cfg.tta)
        by_t = m["dice_by_threshold"]
        best_t = choose_threshold(by_t)
        ckpt["best_threshold"] = float(best_t)
        ckpt["tta"] = cfg.tta
        ckpt["val_dice_at_best_threshold"] = by_t[best_t]
        torch.save(ckpt, path)
        sweep = " ".join(f"{t}:{d:.1f}" for t, d in by_t.items())
        print(f"{name}: validation threshold {best_t} -> patient Dice {by_t[best_t]:.2f}% "
              f"(at {cfg.val_threshold:.2f}: {m['dice']:.2f}%) | sweep {sweep}")
        del model


def main():
    p = argparse.ArgumentParser(description="Train DTCR-U-Net")
    # Data
    p.add_argument("--data", default="data/processed", help="Preprocessed dataset directory")
    p.add_argument("--image-size", type=int, default=None, help="Train at this input size (resized on load); default: as preprocessed")
    p.add_argument("--labeled-ratio", type=float, default=0.4, help="Share of training patients that keep labels (1.0 = fully supervised)")
    p.add_argument("--balance-datasets", type=float, default=0.0, help="Sample slices with weight n_dataset^-p: 0 = natural mix, 1 = each dataset equally")
    p.add_argument("--filter-val", action="store_true", help="Validate on lesion slices only (drops lesion-free context slices)")
    p.add_argument("--num-workers", type=int, default=2, help="DataLoader worker processes")
    # Optimisation
    p.add_argument("--epochs", type=int, default=80, help="Training epochs (paper: 80)")
    p.add_argument("--batch-size", type=int, default=8, help="Batch size per step")
    p.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps (8 x 4 = paper's batch of 32)")
    p.add_argument("--lr", type=float, default=0.001, help="Initial learning rate (paper: 0.001)")
    p.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay")
    p.add_argument("--encoder-lr-mult", type=float, default=0.1, help="Learning-rate factor for the pretrained encoder")
    p.add_argument("--ema-decay", type=float, default=0.0, help="EMA of weights, e.g. 0.999 (0 = off)")
    p.add_argument("--no-amp", action="store_true", help="Disable mixed precision")
    # Loss
    p.add_argument("--beta", type=float, default=0.5, help="Gradient-term weight of L_LSF (paper: 0.5)")
    p.add_argument("--lambda1", type=float, default=0.3, help="L_grad weight in L_DTC (paper: 0.3)")
    p.add_argument("--lambda2", type=float, default=1.0, help="L_interact weight in L_DTC (paper: 1.0)")
    p.add_argument("--consistency-weight", type=float, default=1.0, help="Final value of the lambda_d(t) ramp (paper: 1.0)")
    p.add_argument("--bce-weight", type=float, default=0.0, help="BCE weight in L_seg (0 = paper's pure Dice)")
    p.add_argument("--dice-weight", type=float, default=1.0, help="Dice weight in L_seg")
    p.add_argument("--dice-mode", default="hybrid", choices=["batch", "slice", "hybrid"], help="Dice pooling over a batch")
    p.add_argument("--pos-weight", type=float, default=20.0, help="BCE weight of lesion pixels")
    # Model
    p.add_argument("--arch", default="dtcr", choices=ARCHITECTURES, help="dtcr: paper network; dtcr_resnet34: ImageNet-pretrained ResNet-34 encoder")
    p.add_argument("--no-pretrained", action="store_true", help="Do not load ImageNet weights for dtcr_resnet34")
    p.add_argument("--num-stages", type=int, default=4, help="Paper network depth: 4 (paper) or 5 (legacy)")
    # Validation
    p.add_argument("--no-tta", action="store_true", help="Disable flip test-time augmentation during validation")
    p.add_argument("--fuse-val", action="store_true", help="Average both heads during validation")
    p.add_argument("--val-threshold", type=float, default=0.50, help="Binarisation threshold during training")
    # Output
    p.add_argument("--seed", type=int, default=42, help="Random seed (also fixes the labelled/unlabelled split)")
    p.add_argument("--checkpoints", default="checkpoints", help="Checkpoint directory")
    p.add_argument("--outputs", default="outputs", help="Directory for logs and history")
    args = p.parse_args()

    cfg = DTCRConfig(
        data_dir=args.data,
        image_size=args.image_size,
        labeled_ratio=args.labeled_ratio,
        balance_power=args.balance_datasets,
        num_workers=args.num_workers,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        encoder_lr_mult=args.encoder_lr_mult,
        ema_decay=args.ema_decay,
        beta=args.beta,
        lambda1=args.lambda1,
        lambda2=args.lambda2,
        consistency_weight=args.consistency_weight,
        bce_weight=args.bce_weight,
        dice_weight=args.dice_weight,
        dice_mode=args.dice_mode,
        pos_weight=args.pos_weight,
        arch=args.arch,
        pretrained=not args.no_pretrained,
        num_stages=args.num_stages,
        tta=not args.no_tta,
        fuse_val=args.fuse_val,
        val_threshold=args.val_threshold,
        seed=args.seed,
        checkpoint_dir=args.checkpoints,
        output_dir=args.outputs,
    )
    train(cfg, grad_accum_steps=args.grad_accum, use_amp=not args.no_amp, filter_empty_val=args.filter_val)


if __name__ == "__main__":
    main()
