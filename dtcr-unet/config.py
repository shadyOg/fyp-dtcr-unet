"""All training and model settings in one dataclass.

Defaults are the paper's values (Sec. 4.1 and 4.6). Settings we changed for our
pipeline are passed on the command line by the Kaggle notebook; the values we
actually used are listed in the right-hand comment as "ours: ...".
Every checkpoint stores this config (`vars(cfg)`), so a trained model can
always be rebuilt exactly (utils.load_model_from_checkpoint).
"""

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class DTCRConfig:
    # ---- Data
    data_dir: str = "data/processed"    # output of data/preprocessing.py
    image_size: Optional[int] = None    # resize on load; None = keep preprocessed size   (ours: 512)
    num_workers: int = 2                # DataLoader worker processes
    labeled_ratio: float = 0.4          # share of training patients with labels          (ours: 1.0)
    balance_power: float = 0.0          # dataset-balanced sampling, weight n_dataset^-p  (ours: 0.5)

    # ---- Optimisation (paper Sec. 4.1)
    epochs: int = 80                    #                                                  (ours: 25)
    batch_size: int = 32                # per step; train.py --grad-accum multiplies it
    lr: float = 0.001                   # AdamW initial learning rate
    weight_decay: float = 1e-4          # AdamW weight decay
    min_lr: float = 1e-6                # end of the cosine learning-rate schedule
    encoder_lr_mult: float = 0.1        # learning-rate factor for the pretrained encoder
    ema_decay: float = 0.0              # weight EMA, 0 = off                              (ours: 0.999)

    # ---- Loss weights (paper Sec. 3.1, 4.6, Fig. 7)
    beta: float = 0.5                   # gradient term of L_LSF (Eq. 9)
    lambda1: float = 0.3                # L_grad weight inside L_DTC (Eq. 4)
    lambda2: float = 1.0                # L_interact weight inside L_DTC (Eq. 4)
    consistency_weight: float = 1.0     # final value of the lambda_d(t) ramp (Eq. 10)
    dice_weight: float = 1.0            # Dice term of L_seg (Eq. 8)
    bce_weight: float = 0.0             # BCE term of L_seg, 0 = paper's pure Dice         (ours: 1.0)
    pos_weight: float = 20.0            # BCE weight of lesion pixels                      (ours: 1.0)
    dice_mode: str = "hybrid"           # Dice pooling: batch | slice | hybrid (losses/seg_loss.py)

    # ---- Validation
    tta: bool = True                    # horizontal-flip test-time augmentation
    fuse_val: bool = False              # average both heads instead of seg head only
    val_threshold: float = 0.50         # binarisation threshold during training

    # ---- Model
    arch: str = "dtcr"                  # "dtcr" (paper net) | "dtcr_resnet34"             (ours: dtcr_resnet34)
    pretrained: bool = True             # ImageNet weights for dtcr_resnet34
    in_channels: int = 1                # overwritten from the data (3 for 2.5D)
    n_classes: int = 1                  # one output: lesion vs background
    base_channels: int = 64             # paper net: channels of the first stage
    num_stages: int = 4                 # paper net: 4 stages = 18.65 M parameters (Table 1)
    bilinear: bool = False              # decoder upsampling: transposed conv (False) or bilinear

    # ---- Output & reproducibility
    checkpoint_dir: str = "checkpoints"
    output_dir: str = "outputs"
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
