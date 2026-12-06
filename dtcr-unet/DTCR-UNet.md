# DTCR-U-Net: Pipeline and Code Documentation

This document explains everything in the `dtcr-unet/` folder: the pipeline we ended up with after six rounds of experiments, and what each source file does.

It is **split between the two team members**. Each member owns one half of the codebase, studies it in depth and presents it. Both members read the shared parts.

| Part | Who | Covers |
|---|---|---|
| **Part 0: Shared overview** | both | results, the pipeline at a glance, where the two halves meet |
| **[Part A: Data and evaluation](#part-a-data-and-evaluation)** | Member A | data sources, preprocessing, data loading and augmentation, the level-set target, metrics, threshold choice, testing, ensembling |
| **[Part B: Model and training](#part-b-model-and-training)** | Member B | the network (encoder, attention, skips, decoder, dual heads), the losses, the training loop, the configuration |
| **[Part C: Shared reference](#part-c-shared-reference)** | both | comparison with the paper, how the files call each other, how to run, suggested presentation order, glossary |

Line-level detail lives in the docstrings and comments of each file. This document explains what each file does and how it fits into the whole.

**Paper we started from:** *DTCR-U-Net: a dual-task consistency and multi-scale adaptive attention framework for pneumonia lesion segmentation* (Medical & Biological Engineering & Computing, 2026). It reports a patient-level Dice of **80.10 % ± 2.41** on a MosMedData + LIDC-IDRI hybrid.

---

## How the codebase is divided

The two halves follow the life of a CT scan. Part A takes it from raw scan to training batch, and from prediction to final score. Part B takes a batch in, turns it into a prediction, and learns from the error.

| Member A: Data and evaluation | Lines | Member B: Model and training | Lines |
|---|---|---|---|
| `data/preprocessing.py` | 894 | `models/dtcr_unet.py` | 197 |
| `data/datasets.py` | 379 | `models/dtcr_resnet.py` | 144 |
| `data/level_set.py` | 50 | `models/cce.py`, `msgs.py`, `aef.py`, `mssc.py` | 408 |
| `utils.py` | 168 | `models/encoder.py`, `decoder.py`, `__init__.py` | 115 |
| `evaluate.py` | 230 | `losses/` (4 files) | 369 |
| `ensemble.py` | 164 | `train.py` | 560 |
| | | `config.py` | 62 |
| **Total** | **≈ 1,885** | **Total** | **≈ 1,855** |

Part A has more lines but simpler code (file handling, image processing). Part B has fewer lines but more mathematics (attention, losses). In study effort the two are comparable.

---

# Part 0: Shared overview (both members)

## 0.1 Where we are: results by round

All numbers are **test** patient-level Dice: the mean over the 30 held-out test patients, ± the standard deviation across those patients. The test patients were never used for training or for any choice.

| Round | What changed | Owner of the change | Test Dice | LIDC | MosMed |
|---|---|---|---|---|---|
| R1 | Faithful copy of the paper: its network, 256 px, 40 % of training patients labelled | – | 26.9 % ± 29.2 | 13.4 | 53.8 |
| R2 | LIDC annotation fixes; all training patients labelled | A, B | 42.1 % | 34.1 | 58.2 |
| R3 | Pretrained ResNet-34 encoder (B), lung crop and 2.5D input (A), Dice + BCE (B), TTA and validation threshold (A) | A, B | none (paper network ran out of GPU memory); ResNet reached 49.8 % on validation | | |
| R4 | 512 px input (A), per-run batch-size probe (B), stronger augmentation (A) | A, B | 52.0 % | 45.8 | 64.4 |
| R5 | +100 LIDC patients for training only (A), two-model ensemble (A), steadier threshold rule (A) | A | **60.7 % ± 16.6** | 60.5 | 61.2 |
| R6 | EMA of weights (B), dataset-balanced sampling (A), two-seed ensemble (A), +200 extra LIDC patients (A) | A, B | *implemented, awaiting GPU quota* | | |

The pipeline described here is the **round-6** pipeline: the code currently in this folder.

## 0.2 The pipeline at a glance

`[A]` and `[B]` mark which member owns each step.

```
 RAW DATA                       OFFLINE PREPROCESSING  [A]  (data/preprocessing.py, run once)
 ─────────                      ─────────────────────────────────────────────────────────────
 MosMedData  (NIfTI CT+mask) ─┐  1. load volume, reorient to LPS
 LIDC-IDRI   (DICOM + XML)   ─┼─> 2. LIDC only: rasterise radiologists' outlines (≥2 readers agree)
                              │  3. keep lesion slices ± 2 neighbours
                              │  4. crop a square box around the lungs
                              │  5. HU window [-1000, 400] -> [0, 1], CLAHE
                              │  6. 2.5D: stack slice with its neighbours (3 channels)
                              │  7. resize to 512 x 512
                              └> 8. patient-level split 6:2:2 (+ extra LIDC patients -> train only)
                                     │
                                     ▼   data/processed/{train,val,test}/{images,masks}/*.npy
 DATA LOADING  [A]  (data/datasets.py, data/level_set.py)
   resize-on-load, augmentation, level-set target T(y), dataset-balanced sampling
        │  batch: image (3 x 512 x 512), mask y, level set T(y)          ◄── hand-over A -> B
        ▼
 NETWORK  [B]  DTCR_ResNetUNet (models/)
   ResNet-34 encoder (ImageNet-pretrained) + full-res conv block
   MSAA attention:  CCE ──> MSGS ──> AEF
   bottleneck ──> decoder (5 up-blocks), skips built by MsSC
        ├──> seg head  ──> f1 (segmentation logits)          Task 1
        └──> LSF head  ──> f2 (level set) ──> T⁻¹(f2)          Task 2
        │
        ▼
 LOSS + TRAINING  [B]  (losses/, train.py)
   L = L_seg(Dice+BCE) + L_LSF + λ_d(t)·L_DTC
   AdamW, warm-up + cosine LR, mixed precision, EMA of weights
        │  model outputs f1, f2, T⁻¹(f2)                               ◄── hand-over B -> A
        ▼
 EVALUATION  [A]  (utils.py, evaluate.py, ensemble.py; the metric loop lives in train.py)
   patient-level Dice with flip TTA; threshold chosen on validation patients;
   final test on 30 unseen patients; single models and the 2-model ensemble
```

## 0.3 Where the two halves meet

Both members must understand these points, because questions about them can go to either person.

1. **The batch** (A produces, B consumes). `DualTaskDataset` returns a dictionary per slice:

   | Key | Content |
   |---|---|
   | `image` | 3 × 512 × 512, values in [0, 1] |
   | `mask` | 1 × 512 × 512, binary |
   | `level_set` | 1 × 512 × 512, values in [−1, 1] |
   | `is_labeled` | whether the ground truth may be used |
   | `patient_id`, `dataset` | used for patient-level metrics |

2. **The level set T(y)** (A builds it, B's head predicts it and B's losses compare against it). A signed distance map: negative inside the lesion, positive outside, truncated at **8 pixels** and scaled to [−1, 1] (`data/level_set.py`). The network turns its prediction back into a probability with T⁻¹(z) = sigmoid(−64 · z). The constant **64 is tied to the 8 px truncation**: the first pixel inside a lesion has T(y) = −1/16, and sigmoid(64/16) = sigmoid(4) = 0.98. Change one number and the other must change too.

3. **The model outputs** (B produces, A consumes). Every network returns `(f1_logits, f2_lsf, f2_trans)`. Prediction (`utils.predict_probs`, Part A) uses sigmoid(f1) only, averaged with a mirrored copy (TTA).

4. **Checkpoints** (B writes them, A reads them). `train.py` saves the weights plus the full config. After training it also stores the threshold chosen on validation; A's `calibrate_thresholds` logic decides that threshold, but the function itself lives in `train.py`. `utils.load_model_from_checkpoint` rebuilds the exact network from the saved config.

5. **The metric loop.** `evaluate_dataset` (the patient-level Dice computed every epoch) lives in `train.py`, but it is the same protocol as `evaluate.py`. **Member A explains what it measures. Member B explains when it runs and how its result picks the checkpoint.**

---

# Part A: Data and evaluation

**Owner: Member A.** Files: `data/preprocessing.py`, `data/datasets.py`, `data/level_set.py`, `utils.py`, `evaluate.py`, `ensemble.py`.

## A1. Data sources

| Dataset | What it is | Annotation | What we use |
|---|---|---|---|
| **MosMedData** | Chest CT of COVID-19 patients (Moscow) | Voxel masks of ground-glass opacities and consolidation, NIfTI | The 50 annotated studies |
| **LIDC-IDRI** | Chest CT for lung-nodule research | XML outlines of nodules drawn independently by up to 4 radiologists | 100 patients for the 6:2:2 split, plus 200 more for training only (round 6) |
| COVID-19-CT-Seg | 20 COVID CTs with infection masks | NIfTI | **Not used.** Supported by the code but switched off: adding it inflated the score and does not represent the paper's hybrid |

The two datasets are very different. MosMed lesions are large, diffuse and hazy. LIDC nodules are small, compact and bright. The model must handle both, which is why we report Dice per dataset.

## A2. Offline preprocessing

**File:** `data/preprocessing.py`. It runs once, before training, and writes `.npy` files to `data/processed/`.

### A2.1 Loading and orientation

Volumes are read with SimpleITK and reoriented to **LPS**, the standard radiological orientation: rows run front to back, columns run patient-right to patient-left (`_oriented_arrays`).

**Why:** without this step, MosMed slices were stored transposed relative to LIDC slices. The network then saw lungs the "wrong way round" half of the time.

### A2.2 LIDC: turning radiologist outlines into masks

LIDC has no mask files, only XML outlines. `_extract_nodule_masks_from_xml` rasterises them:

1. **Slice placement by DICOM instance UID.** Each outline names the exact DICOM image it was drawn on (`imageSOP_UID`). We map that UID to its slice index; the z-coordinate is used only as a fallback. Placing outlines by rounded z-position put some on the wrong slice. This was one of the round-2 fixes.
2. **Holes.** Outlines marked `inclusion=FALSE` describe holes and are subtracted, not added.
3. **Reader agreement.** Each radiologist (reading session) votes once per pixel. A pixel counts as lesion when **at least 2 readers agree** (or 1, if only one reader outlined anything). This is the usual LIDC consensus rule and removes single-reader disagreements.
4. **Nodules under 3 mm** are marked by a single point, not an outline, and are skipped.

The XML file of each patient is found by matching the CT's `SeriesInstanceUID` (`_build_xml_uid_index`).

### A2.3 Slice selection

`select_slices` keeps every slice that contains lesion, plus **2 neighbours above and below** (paper Sec. 4.1). The lesion-free neighbours teach the model what "no lesion" looks like and make validation count false positives.

### A2.4 Lung crop

`lung_bbox` finds the lungs and crops a square box around them. Lungs are taken as the air regions (< −400 HU) that do not touch the image border; outside air does touch it. The box is widened to include every lesion and padded by 8 %.

**Why:** a CT slice is mostly table, body wall and outside air. Cropping before resizing spends the 512 × 512 pixels on the lungs, so a small nodule covers more pixels.

### A2.5 Intensity normalisation

`normalize_ct_slice`:

- **HU window [−1000, 400] → [0, 1].** This covers air, lung tissue, soft tissue and lesions; bone is saturated.
- **CLAHE** (contrast-limited adaptive histogram equalisation) brings out faint ground-glass opacities.

### A2.6 2.5D input

`save_case_slices` stores every slice together with its neighbour above and below as a **3-channel image**: above, the slice itself, below. The mask belongs to the centre slice.

**Why:** a radiologist scrolls through neighbouring slices to tell a nodule (a blob that appears and disappears) from a vessel (a tube that continues). 2.5D gives the network that context at 2D cost, and 3 channels map directly onto the pretrained network's RGB input.

### A2.7 Resizing

`resize_slice` resizes to 512 × 512. Downsampling uses area averaging. A mask pixel is kept when at least half of it was lesion, which keeps lesion area unbiased where nearest-neighbour sampling would randomly drop thin structures. Images are saved as float16 and masks as uint8.

### A2.8 Patient-level split

`split_cases` assigns whole **patients**, never single slices, to train / val / test in a 6:2:2 ratio with a fixed seed. Slices of one patient are highly similar, so splitting by slice would leak test information into training.

| Split | MosMed | LIDC (core 100) | LIDC extra (R6) | Total patients |
|---|---|---|---|---|
| Train | 30 | 60 | +200 | 290 |
| Validation | 10 | 20 | – | 30 |
| Test | 10 | 20 | – | 30 |

`process_lidc_dataset` adds `extra_train_patients` **only to training**. The first 100 usable patients, and therefore the validation and test patients, are exactly the same as without extras, so results stay comparable across rounds.

### A2.9 Quality check

`lesion_contrast` measures the mean brightness inside each mask minus a thin ring around it. A correctly placed nodule mask is brighter than its surroundings; a mask shifted off its lesion is not. Cases below 0.05 are listed in the manifest as possibly misaligned. This check is meaningful for LIDC nodules; MosMed ground-glass is naturally low-contrast.

## A3. Loading, augmentation and targets

**File:** `data/datasets.py`. This runs on the fly for every training batch.

For each slice, `DualTaskDataset.__getitem__`:

1. Loads the image (3 × H × W) and mask.
2. Optionally resizes them to the run's input size (`image_size`), so one 512 px preprocessing run can serve models trained at 256 or 512.
3. **Augments** training slices only (`_augment`), applying the same geometric change to image and mask:

   | Augmentation | Probability | Range | Simulates |
   |---|---|---|---|
   | Horizontal flip | 50 % | – | left/right lung symmetry |
   | Rotation | 50 % | ±15° | patient positioning |
   | Zoom (scale + crop/pad) | 50 % | 0.85–1.2× | body size, field of view |
   | Gamma | 50 % | 0.8–1.25 | reconstruction kernels |
   | Contrast / brightness | 50 % | ×0.9–1.1, ±0.05 | scanner differences |
   | Gaussian noise | 30 % | σ = 0.02 | low-dose noise |

4. Computes the **level-set target T(y)** from the final, augmented mask (`data/level_set.py`). Because it is computed after augmentation, the mask and its level set always describe the same lesion.

### The level-set target T(y) (paper Eq. 1)

The level set is a **signed distance map**: for every pixel, its distance to the lesion boundary, negative inside the lesion and positive outside. We truncate it at **8 pixels** and scale it to [−1, 1]:

```
mask:       0 0 0 1 1 1 1 0 0 0
T(y):     +1 ... +0.06 -0.06 -0.19 ... (-1 deep inside) ... +0.06 ... +1
```

**Why truncate?** If the distance were divided by the image size, a 10-pixel nodule would only reach about −0.02 inside, while the background would ramp up to +0.5. The regression loss would then be dominated by background and small lesions would be invisible to Task 2. With truncation, every lesion, large or small, gets a strong and local signal.

### Sampling

`get_dataloaders` builds batches in one of three ways:

- **Dataset-balanced sampling** (`balance_power = 0.5`, our runs). A slice from dataset *d* is drawn with probability proportional to n_d^−0.5. After adding 200 extra LIDC patients, LIDC slices far outnumber MosMed slices; balancing stops MosMed from being drowned out.
- **Two-stream sampling** (only when `labeled_ratio < 1`, the paper's semi-supervised setting). Every batch is half labelled and half unlabelled.
- Plain shuffling otherwise.

Validation and test loaders are never augmented and keep every slice.

## A4. Validation metrics, threshold choice, testing and ensembling

### A4.1 Patient-level Dice (the paper's protocol)

The true positives, false positives, false negatives and true negatives of **all slices of a patient** are summed. One Dice is computed per patient, then the **mean ± std across patients** is reported (paper Table 2). This is done by `evaluate_dataset` (in `train.py`, every epoch) and by `evaluate.py` (final test).

The "± 16.6" in round 5 is that spread: some patients score 80 %+ and some much lower. A per-dataset breakdown (`dice_mosmed`, `dice_lidc`) shows which dataset limits the score.

| Metric | Formula | Meaning |
|---|---|---|
| Dice | 2TP / (2TP + FP + FN) | overlap between prediction and ground truth |
| Sensitivity | TP / (TP + FN) | share of lesion pixels found |
| Specificity | TN / (TN + FP) | share of background pixels left alone |
| Accuracy | (TP + TN) / all pixels | |

### A4.2 Test-time augmentation (TTA)

`utils.predict_probs` also predicts on the left-right mirrored slice, mirrors that prediction back and averages the two. This is free accuracy, because lungs are roughly symmetric.

### A4.3 Threshold chosen on validation

After training, `calibrate_thresholds` sweeps thresholds from 0.10 to 0.90 on the **validation** patients. `utils.choose_threshold` keeps 0.5 unless another value in [0.3, 0.7] wins by more than 0.5 Dice points; this is conservative, because 30 validation patients are noisy. The chosen value is stored in the checkpoint and used at test time. The test set is touched exactly once.

### A4.4 Ensemble

`ensemble.py` runs each trained model at its own input size, upsamples its probability map to the native 512 px resolution, and **averages the models' probabilities**. Independently trained models make partly different mistakes, so the average is usually better than either one alone. Thresholds are again chosen on validation.

## A5. Part A files

### `data/preprocessing.py`

Section A2 above. Run once.

| Group | Functions |
|---|---|
| Slice helpers | `normalize_ct_slice`, `resize_slice`, `volume_is_hu`, `select_slices` |
| Volume loading | `_oriented_arrays` (LPS reorientation), `load_nifti_pair` |
| Split and save | `split_cases` (6:2:2 by patient), `lung_bbox`, `save_case_slices` (crop → window → CLAHE → 2.5D → resize → save), `lesion_contrast` / `contrast_report` |
| MosMed | `find_mosmed_files`, `process_mosmed_dataset` (via the shared NIfTI driver `_process_nifti_dataset`) |
| COVID-19-CT-Seg (optional) | `find_covid19_files`, `_resolve_listed_file` (picks the infection mask, not the lung mask of the same file name), `process_covid19_dataset` |
| LIDC | `_find_ct_series_folder`, `_build_xml_uid_index`, `_extract_nodule_masks_from_xml` (outline rasterisation with reader voting), `process_lidc_dataset` |

`process_lidc_dataset` visits patients in a seeded order and stages each usable patient. Once enough are collected, it draws the 6:2:2 split over the core patients and moves the extras into train.

Each dataset writes a manifest JSON with counts and the contrast check.

### `data/datasets.py`

Section A3 above.

- `parse_stem` reads (dataset, patient) from a file name such as `lidc_LIDC-IDRI-0072_s41.npy`.
- `DualTaskDataset` loads, resizes, augments and builds the targets; `summary()` counts labelled and unlabelled patients.
- `TwoStreamBatchSampler` is used for semi-supervised runs only.
- `get_dataloaders` chooses the sampling scheme and builds the three loaders.
- `_seed_worker` gives each loader worker its own random stream, so augmentations differ between workers.

### `data/level_set.py`

`compute_level_set(mask)` returns the 8-pixel-truncated signed distance in [−1, 1], negative inside, with a half-pixel shift so the zero level lies exactly on the boundary.

- It is its own small module (numpy + scipy only) so the dataset can import it cheaply.
- `LSF_TRUNC_PX = 8` must stay consistent with `LSF_INVERSE_K = 64` in `models/dtcr_unet.py` (see 0.3).

### `utils.py`

Helpers shared by training, evaluation and ensembling:

- `confusion_metrics`: Dice, sensitivity, specificity and accuracy from TP/FP/FN/TN; the single definition of the metrics.
- `compute_binary_metrics`: per-slice metrics, plus F1 and the optional Hausdorff distance.
- `predict_probs`: model forward pass with optional flip TTA and optional head fusion.
- `choose_threshold`: the conservative validation threshold rule.
- `load_model_from_checkpoint` / `save_checkpoint`.
- `SWEEP_THRESHOLDS`: 0.10 … 0.90.

### `evaluate.py`

`evaluate_checkpoint()` loads one checkpoint (threshold and TTA come from the checkpoint) and predicts every test slice. It reports:

- patient-level metrics (headline) and per-dataset Dice;
- lesion-slice metrics and all-slice metrics.

It writes `test_metrics.json` and comparison figures (CT, ground truth, prediction, Task-2 map).

### `ensemble.py`

`run_ensemble()` loads several checkpoints.

- `collect_counts()` predicts val and test once per model at the model's own input size, upsamples each prediction to native resolution, and accumulates per-patient confusion counts at every threshold for each model and for the average.
- Thresholds are chosen on validation (`sweep`, `choose_threshold`) and applied once to test (`summarise`).
- Writes `ensemble_metrics.json`.

## A6. Questions Member A should be ready for

| Question | Short answer |
|---|---|
| Why split by patient, not by slice? | Slices of one patient look alike; a slice split leaks test information into training and inflates Dice. |
| Why crop the lungs? | More of the 512 × 512 pixels land on the lungs, so small nodules become larger on the input. |
| Why 2.5D and not full 3D? | Through-plane context at 2D cost and GPU memory, and it fits the 3-channel pretrained encoder. |
| What was wrong with the LIDC masks before round 2? | Outlines placed by rounded z went to the wrong slice, holes were filled in, and single-reader marks were kept. Fixed by UID placement, hole subtraction and ≥2-reader consensus. |
| Why add extra LIDC patients only to training? | More training data, while validation and test patients stay identical, so results remain comparable with earlier rounds. |
| Why patient-level Dice? | It is the paper's protocol (Table 2), and it counts false positives on lesion-free slices of each patient. |
| What does ± 16.6 mean? | The standard deviation of Dice across the 30 test patients, not an error bar of the mean. |
| Is choosing the threshold cheating? | No: it is chosen on validation patients only, then applied once to test. |
| Why not use COVID-19-CT-Seg? | It is not part of the paper's hybrid, and adding it inflated the score without being a fair comparison. |
| Why does an ensemble help? | Independently trained models make partly different errors; averaging cancels some of them. |

---

# Part B: Model and training

**Owner: Member B.** Files: `models/` (all), `losses/` (all), `train.py`, `config.py`.

## B1. The network

**Files:** `models/dtcr_resnet.py` (our network) and `models/dtcr_unet.py` (the paper's network). Both are built from the same blocks: `encoder.py`, `decoder.py`, `cce.py`, `msgs.py`, `aef.py` and `mssc.py`.

### B1.1 Overall shape for a 512 × 512 input

| Stage | Tensor | Produced by |
|---|---|---|
| input | 3 × 512 × 512 | 2.5D slice stack (from Part A) |
| e0 | 32 × 512 × 512 | `stem0`: new ConvBlock at full resolution |
| e1 | 64 × 256 × 256 | ResNet stem (7×7 conv, stride 2) |
| e2 | 64 × 128 × 128 | max-pool + ResNet `layer1` |
| e3 | 128 × 64 × 64 | `layer2` |
| e4 | 256 × 32 × 32 | `layer3` |
| e5 | 512 × 16 × 16 | `layer4` |
| CCE | 512 × 16 × 16 | channel attention over e2..e5 |
| MSGS | 128 × 16 × 16 | spatial attention + multi-scale convs |
| AEF | 128 × 16 × 16 | fusion of CCE and MSGS |
| bottleneck | 512 × 16 × 16 | concat(e5, AEF) → 3×3 conv |
| decoder | 256@32 → 128@64 → 64@128 → 64@256 → 32@512 | 5 `DecoderUpBlock`s with MsSC skips |
| f1 | 1 × 512 × 512 | segmentation head (1×1 conv) |
| f2 | 1 × 512 × 512 | level-set head (3×3 conv → 1×1 conv → tanh) |
| T⁻¹(f2) | 1 × 512 × 512 | sigmoid(−64 · f2) |

Total: **34.58 M parameters**, of which 21.28 M are the pretrained ResNet-34 layers. The paper's network as implemented in `dtcr_unet.py` has 17.68 M (paper Table 1: 18.65 M).

### B1.2 Encoder: ImageNet-pretrained ResNet-34

The paper uses a randomly initialised U-Net encoder. We replaced it with **ResNet-34 pretrained on ImageNet** (torchvision `IMAGENET1K_V1`). Everything after the encoder (MSAA, MsSC, decoder, dual heads) is the paper's design.

- **Why:** we have a few hundred annotated patients. Filters that already detect edges, blobs and textures transfer well to CT and generalise better than filters learnt from scratch on small data (transfer learning).
- **What is replaced:** only the encoder; the classification parts of ResNet (average pool, fully connected layer) are dropped.
- **Input normalisation:** the pretrained layers expect ImageNet-normalised RGB, so the [0, 1] input is normalised with the ImageNet mean and std first (`_imagenet_normalise`).
- **Extra full-resolution block `e0`:** ResNet's first layer already halves the resolution. A small ConvBlock on the raw input keeps full-resolution detail for the last decoder step, which matters for tiny nodules.

### B1.3 MSAA: Multi-Scale Adaptive Attention (paper Sec. 3.2)

Three modules applied in sequence to the deepest four encoder outputs (e2..e5):

**CCE: Channel Contextual Enhancement** (`cce.py`, Eqs. 11–16). *Which features matter?*

1. Each of the 4 scales → 1×1 conv to 128 channels → average-pool to 16 × 16 → stack: 512 channels.
2. Add a learnable positional encoding.
3. **Channel self-attention**: each channel (a 256-value vector) attends to all 512 channels, so fine-scale texture channels can borrow context from coarse semantic channels. The 512 × 512 similarity matrix is instance-normalised before the softmax.
4. **GCP calibration**: from the channel averages, small MLPs predict a per-channel scale γ ∈ (0, 1) and shift β (like squeeze-and-excitation).

**MSGS: Multi-Scale Global Spatial** (`msgs.py`, Eqs. 17–21). *Where to look?*

1. **Spatial self-attention** over the 256 grid positions: each position attends to every other, giving global context that local convolutions lack (for example, relating lesions in both lungs).
2. Residual connection.
3. Parallel **3×3, 5×5 and 7×7** convolutions for small, medium and large structures, mixed with learnable softmax weights.

**AEF: Attention Embedding Fusion** (`aef.py`, Eqs. 22–26). *Combine both views.*

- Both inputs are projected to 128 channels.
- A_c (softmax over channels) weights the CCE features; A_s (softmax over positions) weights the MSGS features.
- F_AEF = A_c · F'_CCE + A_s · F'_MSGS.
- Both weight maps are rescaled to mean 1 so neither branch is shrunk.

The attention modules run in float32 even during mixed-precision training, because softmax over large dot products overflows float16.

### B1.4 Bottleneck

The AEF output (16 × 16) is resized to e5's size (also 16 × 16 at 512 px input), concatenated with e5 and fused by a 3×3 conv. This injects the attention result into the deepest features before decoding.

### B1.5 MsSC skip connections (paper Sec. 3.3)

**File:** `mssc.py`, Eqs. 27–30.

In a plain U-Net, each decoder step receives the encoder output of the same size. MsSC instead builds each skip from **three neighbouring scales** (target, finer neighbour, coarser neighbour):

- **dense** = 3×3 conv of the concatenation of all three (reduced to 1/3 of the channels each, resized to the target size).
- **residual** = target + 1×1 conv of the coarse scale.
- **output** = a1·conv3×3(dense) + a2·conv5×5(dense) + residual, with learnable a1 and a2.

This narrows the "semantic gap" between shallow encoder features (edges) and deep decoder features (what is lesion).

### B1.6 Decoder

Each `DecoderUpBlock`:

1. Doubles the resolution with a learned 2×2 transposed convolution.
2. Concatenates the MsSC skip.
3. Applies a ConvBlock.

Five blocks bring 16 × 16 back to 512 × 512; the last one uses e0 directly as its skip.

### B1.7 Dual heads and the inverse transform (paper Sec. 3.1)

| Output | Head | Meaning |
|---|---|---|
| **f1** (Task 1) | 1×1 conv → logits (clamped to ±20) | sigmoid(f1) = probability of lesion per pixel |
| **f2** (Task 2) | 3×3 conv + BN + ReLU → 1×1 conv → tanh | predicted level set in [−1, 1] |
| **T⁻¹(f2)** | sigmoid(−64 · f2) | the level set turned back into a probability map |

**Why k = 64:** see hand-over point 2 in section 0.3. In short, T⁻¹(T(y)) ≈ y: the transform exactly undoes Part A's target construction.

At prediction time we use sigmoid(f1) only. f2 exists to shape training through the losses in section B2.

## B2. The loss function

**Files:** `losses/`. The total loss (paper Eq. 10):

```
L_total = L_seg  +  L_LSF  +  λ_d(t) · L_DTC
```

### B2.1 L_seg: segmentation loss (`seg_loss.py`)

The paper uses Soft Dice only. We use **Dice + binary cross-entropy (BCE)** with weights 1 : 1. This compound loss is the standard choice in medical segmentation (nnU-Net uses it by default).

- **Dice** measures overlap and ignores the enormous number of background pixels (lesion is well under 1 % of a slice).
- **BCE** gives every pixel a smooth gradient, which stabilises early training when Dice is near zero.

Dice is pooled in **"hybrid" mode**: the average of

- one Dice over the whole batch (robust on empty slices: a few stray pixels cost little), and
- the mean per-slice Dice over slices containing lesion (every lesion counts equally, so a 20-pixel nodule is not outweighed by a 3000-pixel consolidation).

### B2.2 L_LSF: level-set loss (`lsf_loss.py`, Eq. 9)

```
L_LSF = MSE(f2, T(y)) + β · MSE(∇f2, ∇T(y)),     β = 0.5
```

This makes Task 2 regress the signed-distance map and line up its edges (Sobel gradients, `gradients.py`) with the true boundary.

### B2.3 L_DTC: dual-task consistency (`dtc_loss.py`, Eqs. 4–7)

This term asks the two heads to agree. It needs **no ground truth**.

```
L_DTC = L_main + λ1 · L_grad + λ2 · L_interact,        λ1 = 0.3, λ2 = 1.0
```

- **L_main** = MSE(sigmoid(f1), T⁻¹(f2)): the two probability maps should match.
- **L_grad** = MSE of their Sobel gradients: their edges should be in the same place.
- **L_interact** penalises contradictions:
  - f1 says lesion where f2 says outside (false positive), and
  - f1 says background where f2 says inside (false negative).

  Each is averaged over its own region so the background does not dominate.

**λ_d(t) = exp(−5 · (1 − t/T)²)** ramps the consistency weight from 0.007 to 1 over training. Early on both heads are poor, and forcing agreement would make them agree on wrong answers. The ramp advances every iteration.

### B2.4 Supervised or semi-supervised?

The paper is semi-supervised: only 40 % of training patients keep their labels, and L_DTC learns from the rest. In round 2 we measured the two settings:

| Setting | Test Dice |
|---|---|
| All labels | 42.1 % |
| 40 % labels | 33.3 % |

Since round 2 we train **fully supervised** (`labeled_ratio = 1.0`). L_DTC is kept as a regulariser: it couples the region view (f1) with the boundary view (f2). The semi-supervised code path is still available and tested.

## B3. Training

**File:** `train.py`.

| Setting | Value | Why |
|---|---|---|
| Optimiser | AdamW, lr 1e-3, weight decay 1e-4 | paper's lr; AdamW decouples weight decay correctly |
| Encoder learning rate | lr × 0.1 for the pretrained layers | fine-tuning: adapt the ImageNet filters without destroying them |
| Schedule | 5-epoch linear warm-up (from 10 %), then cosine decay to 1e-6 | warm-up avoids large early updates; cosine anneals smoothly |
| Epochs | 25 | round 5's model peaked at epoch 12 of 40 |
| Batch | probed per run × gradient accumulation = 32 | paper's batch size, fitted into GPU memory |
| Mixed precision | float16 autocast + GradScaler | about 2× faster and less memory on T4 GPUs |
| Gradient clipping | norm 1.0 | guards against rare exploding batches |
| Non-finite batches | skipped | one NaN batch cannot corrupt the weights |
| EMA of weights | decay 0.999 | the averaged model is smoother and less sensitive to the last noisy updates; it is the model validated and saved |
| Seeds | 2 runs (42 and 7) | two independent models for the ensemble (Part A) |

**Every epoch:**

1. Train (`train_one_epoch`).
2. Validate (`evaluate_dataset`, with flip TTA; the metric itself is explained in A4).
3. Log a line with every loss term and metric.
4. Save checkpoints.

**Checkpoints:**

- `best_model.pth`: lowest validation loss. This is the paper's rule and our headline model.
- `best_dice_model.pth`: highest validation Dice.
- `last_model.pth`: the final epoch.

Each checkpoint stores the full config, so `utils.load_model_from_checkpoint` can rebuild the exact network later.

## B4. Part B files

### `config.py`

A single `DTCRConfig` dataclass holding every hyperparameter.

- Defaults are the paper's values; the values we use are noted beside each field as "ours: …" and are passed on the command line by the Kaggle notebook.
- `train.py` stores `vars(cfg)` inside every checkpoint, which is how evaluation rebuilds the exact model.

### `train.py`

The training entry point.

- `main()` parses the command line into a `DTCRConfig` and calls `train()`.
- `train()`:
  1. builds the data loaders (Part A's `get_dataloaders`);
  2. builds the model (`models.build_model`), the loss (`DTCRTotalLoss`), the optimiser (`build_optimizer`: two learning-rate groups) and the schedule (`build_scheduler`: warm-up + cosine);
  3. optionally wraps the model in an EMA;
  4. runs the epoch loop and saves checkpoints;
  5. finally calls `calibrate_thresholds` (the rule is explained in A4.3).
- `train_one_epoch()` is the inner loop: forward pass, loss, scaled backward pass, gradient accumulation, clipping, optimiser step, EMA update, plus a safety reset of the gradient scaler.
- `evaluate_dataset()` computes every validation metric in one pass, including the threshold sweep (the metrics are Part A's material; see 0.3, point 5).
- `print_epoch()` writes the one-line epoch log.

### `models/__init__.py`

`build_model(arch, …)` returns `DTCR_ResNetUNet` for `"dtcr_resnet34"` or `DTCR_UNet` for `"dtcr"`. It is used by `train.py` and by `utils.load_model_from_checkpoint`.

### `models/dtcr_resnet.py`

`DTCR_ResNetUNet`, the network of our pipeline (section B1).

- Builds the ResNet-34 encoder plus `stem0`, MSAA, bottleneck, four MsSC blocks, five decoder blocks and the dual heads.
- `PRETRAINED_PREFIXES` names the pretrained layers that `train.py` puts in the low-learning-rate group.

### `models/dtcr_unet.py`

- `DTCR_UNet` is the paper's network: 4-stage U-Net encoder (64→512 channels), MSAA, 3 MsSC skips and 3 decoder blocks. It is used in rounds 1–5 as the comparison "paper net".
- `num_stages=5` is a legacy layout kept only so the first checkpoint we trained, which the web demo in `backend/` still loads, keeps working.
- The file also holds the parts both networks share:
  - `inverse_level_set_transform` (T⁻¹, k = 64);
  - `make_lsf_head` (the level-set head);
  - `dual_task_heads`, which applies both heads and T⁻¹.

### `models/encoder.py`

- `ConvBlock`: two (3×3 conv → BatchNorm → ReLU), the basic U-Net block.
- `EncoderBlock`: max-pool then ConvBlock.

### `models/decoder.py`

`DecoderUpBlock`: transposed convolution ×2 (or bilinear), concatenate the skip, then ConvBlock.

### `models/cce.py`

`ChannelContextualEnhancement`: multi-scale embedding to a 16 × 16 grid, positional encoding, channel self-attention with instance normalisation, and GCP scale/shift calibration.

### `models/msgs.py`

`MultiScaleGlobalSpatial`: spatial self-attention plus residual, then learnable mixing of 3×3, 5×5 and 7×7 convolutions.

### `models/aef.py`

`AttentionEmbeddingFusion`: channel weights A_c and spatial weights A_s, rescaled to mean 1, applied as F = A_c·F'_CCE + A_s·F'_MSGS. A `legacy` branch serves only the old 5-stage checkpoint.

### `models/mssc.py`

`MultiScaleSkipConnection`: dense fusion of three scales, a residual path, and adaptive 3×3/5×5 refinement.

### `losses/seg_loss.py`

- `DiceLoss` has three pooling modes (`batch`, `slice`, `hybrid`).
- `SupervisedSegLoss` computes Dice from sigmoid(logits) and adds BCE-with-logits when `bce_weight > 0`.

### `losses/lsf_loss.py`

`SupervisedLSFLoss`: MSE between the predicted and target level sets plus β × MSE between their Sobel gradients.

### `losses/dtc_loss.py`

- `get_dynamic_consistency_weight` computes the λ_d(t) ramp.
- `DualTaskConsistencyLoss` computes L_main, L_grad and L_interact.
- `DTCRTotalLoss` combines everything. It applies the supervised terms to labelled samples only and the consistency term to all samples, and returns the total plus every term for logging.

### `losses/gradients.py`

`sobel_gradients(x)`: horizontal and vertical Sobel gradients (scaled by 1/8, replicate padding). It is the single gradient operator used by L_LSF and L_DTC.

## B5. Questions Member B should be ready for

| Question | Short answer |
|---|---|
| What exactly does the pretrained encoder replace? | Only the encoder. MSAA, MsSC, decoder and both heads are the paper's design, trained from scratch. |
| Why a smaller learning rate for the encoder? | Its ImageNet filters are already useful; a 10× smaller rate adapts them to CT without erasing them (fine-tuning). |
| What is the difference between CCE and MSGS? | CCE weighs feature channels (what to look for); MSGS weighs image positions (where to look). AEF combines them. |
| Why does the attention run at 16 × 16? | Self-attention cost grows with the square of the number of positions; a 16 × 16 grid keeps it affordable. |
| Why two heads if prediction uses only f1? | The level-set head and the consistency loss force the segmentation to respect lesion boundaries during training. |
| Why k = 64 in T⁻¹? | It matches the 8-pixel truncation of the target, so T⁻¹(T(y)) reproduces the mask. |
| Why is λ_d ramped up? | Early predictions are poor; forcing the heads to agree too soon makes them agree on wrong answers. |
| Is the model semi-supervised? | No, fully supervised since round 2 (+8.8 Dice over 40 % labels). The consistency loss stays as a regulariser. |
| Why Dice + BCE instead of Dice only? | Dice handles class imbalance; BCE gives stable per-pixel gradients early in training. Standard compound loss. |
| What does EMA do? | Keeps a running average of the weights; the averaged model generalises better and is the one we save. |
| Which checkpoint is reported? | `best_model.pth`, lowest validation loss: the paper's own selection rule. |

---

# Part C: Shared reference

## C1. Our pipeline vs the paper

| Aspect | Paper | Ours | Reason | Owner |
|---|---|---|---|---|
| Encoder | U-Net encoder, random init | ResNet-34, ImageNet-pretrained | transfer learning for small data | B |
| Input | 1 slice, 256 px, full slice | 3 slices (2.5D), 512 px, lung crop | through-plane context; more pixels per lesion | A |
| MSAA, MsSC, dual heads, T⁻¹ | yes | yes (unchanged) | | B |
| Labels | 40 % of patients (semi-supervised) | 100 % (fully supervised) | +8.8 Dice points in our test | B |
| L_seg | Soft Dice | Dice (hybrid pooling) + BCE | standard compound loss | B |
| L_LSF, L_DTC, λ_d(t) ramp | yes | yes (L_interact region-normalised) | | B |
| T⁻¹ regularisers R(z), S(z) | in Eq. 2 | omitted | gradient terms of the losses already constrain smoothness | B |
| LIDC masks | not specified | UID placement, holes, ≥2-reader consensus | correct slice placement and standard consensus | A |
| Training patients | not specified | 290 (incl. 200 extra LIDC, train only) | more data; val/test unchanged | A |
| Augmentation | not specified | flip, rotation, zoom, gamma, contrast, noise | | A |
| EMA | no | yes | standard accuracy technique | B |
| Balanced sampling, TTA, ensemble | no | yes | standard accuracy techniques | A |
| Model selection | lowest val loss | lowest val loss (+ best-Dice copy) | same rule | B |
| Metric | patient-level Dice, 30 test patients | patient-level Dice, 30 test patients | same protocol | A |

## C2. Folder layout and how the files call each other

```
dtcr-unet/
├── config.py            [B] all settings in one dataclass
├── train.py             [B] training loop, validation, checkpointing, threshold calibration
├── evaluate.py          [A] test-set evaluation of one checkpoint
├── ensemble.py          [A] test-set evaluation of several checkpoints and their average
├── utils.py             [A] metrics, prediction with TTA, threshold rule, checkpoint I/O
├── requirements.txt         Python packages
├── data/
│   ├── preprocessing.py [A] raw CT + annotations  ->  .npy slices (offline, once)
│   ├── datasets.py      [A] .npy slices -> augmented training batches
│   └── level_set.py     [A] mask -> signed-distance target T(y)
├── models/
│   ├── __init__.py      [B] build_model(arch) factory
│   ├── dtcr_resnet.py   [B] our network: DTCR-U-Net on a pretrained ResNet-34
│   ├── dtcr_unet.py     [B] the paper's network; T⁻¹ transform; shared dual heads
│   ├── encoder.py       [B] ConvBlock, EncoderBlock
│   ├── decoder.py       [B] DecoderUpBlock
│   ├── cce.py           [B] MSAA part 1: channel attention
│   ├── msgs.py          [B] MSAA part 2: spatial attention + multi-scale convs
│   ├── aef.py           [B] MSAA part 3: fusion
│   └── mssc.py          [B] multi-scale skip connections
└── losses/
    ├── seg_loss.py      [B] L_seg: Dice (+ BCE)
    ├── lsf_loss.py      [B] L_LSF: level-set regression
    ├── dtc_loss.py      [B] L_DTC, λ_d(t) ramp, total loss
    └── gradients.py     [B] Sobel gradient operator shared by the losses
```

```
train.py ──> config.DTCRConfig
         ──> data.datasets.get_dataloaders ──> data.level_set.compute_level_set          [A]
         ──> models.build_model ──> models.dtcr_resnet / models.dtcr_unet ──> cce, msgs, aef, mssc,
         │                                                                     encoder, decoder
         ──> losses.dtc_loss.DTCRTotalLoss ──> seg_loss, lsf_loss, gradients
         ──> utils (predict_probs, confusion_metrics, choose_threshold, checkpoints)       [A]

evaluate.py / ensemble.py ──> utils.load_model_from_checkpoint ──> models.build_model    [B]
                          ──> data.datasets.get_dataloaders, utils.predict_probs

data/preprocessing.py  (standalone, run before everything else)
```

## C3. Suggested presentation order

The talk follows the data through the pipeline, so the hand-overs happen at natural points.

| # | Section | Speaker | Content |
|---|---|---|---|
| 1 | Problem and paper | A or B | pneumonia lesion segmentation; the paper's method and its 80.10 % |
| 2 | Data | **A** | MosMed and LIDC, the LIDC mask fixes, preprocessing, split, augmentation, level-set target |
| 3 | Network | **B** | ResNet-34 encoder, MSAA (CCE, MSGS, AEF), MsSC, decoder, dual heads, T⁻¹ |
| 4 | Learning | **B** | the three losses, the λ_d ramp, fully supervised vs semi-supervised, training settings, EMA |
| 5 | Evaluation and results | **A** | patient-level Dice, TTA, validation threshold, ensemble, results by round |
| 6 | Comparison and next steps | both | table C1, round 6, limitations, Q&A |

## C4. How to run it

The Kaggle notebook `notebooks/kaggle_dtcr_unet.ipynb` runs all of this end to end. The equivalent commands, from inside `dtcr-unet/`:

```bash
# 1. Preprocess (once)                                                            [A]
python data/preprocessing.py --mosmed <mosmed_dir> --lidc <lidc_dir> --out data/processed \
    --size 512 --context 2 --max-patients 100 --extra-lidc-train 200 --seed 42

# 2. Train (repeat with --seed 7 for the second ensemble member)                  [B]
python train.py --data data/processed --arch dtcr_resnet34 --labeled-ratio 1.0 --image-size 512 \
    --epochs 25 --batch-size 8 --grad-accum 4 --lr 1e-3 --encoder-lr-mult 0.1 \
    --bce-weight 1.0 --pos-weight 1.0 --dice-mode hybrid --ema-decay 0.999 --balance-datasets 0.5 \
    --seed 42 --checkpoints checkpoints/s42 --outputs outputs/s42

# 3. Test one model                                                               [A]
python evaluate.py --checkpoint checkpoints/s42/best_model.pth --data data/processed --out outputs/eval_s42

# 4. Test the ensemble                                                            [A]
python ensemble.py --data data/processed --out outputs/ensemble \
    --checkpoints checkpoints/s42/best_model.pth checkpoints/s7/best_model.pth
```

Tests live in `tests/` at the repository root. `tests/test_pipeline.py` runs preprocessing, training, evaluation and ensembling end to end on synthetic volumes.

## C5. Glossary

| Term | Meaning |
|---|---|
| **HU (Hounsfield Unit)** | CT intensity scale: air −1000, water 0, bone +400 and above |
| **Window** | the HU range mapped to [0, 1]; values outside it are clipped |
| **CLAHE** | contrast-limited adaptive histogram equalisation: local contrast boost |
| **LPS** | Left-Posterior-Superior, the DICOM standard patient orientation |
| **2.5D** | feeding neighbouring slices as extra channels to a 2D network |
| **Level set / signed distance** | per-pixel distance to the boundary, negative inside the lesion |
| **Dice** | 2·overlap / (prediction size + ground-truth size); 1 = perfect |
| **Patient-level Dice** | Dice computed per patient volume, then averaged over patients |
| **Sensitivity / specificity** | share of lesion pixels found / of background pixels left unmarked |
| **Transfer learning** | starting from weights learnt on another task (ImageNet) |
| **Fine-tuning** | further training of pretrained weights, usually with a smaller learning rate |
| **Self-attention** | every element is updated as a weighted mix of all elements, weights from their similarity |
| **Mixed precision (AMP)** | computing in float16 where safe for speed, float32 where needed |
| **Gradient accumulation** | summing gradients of several small batches before one optimiser step |
| **EMA** | exponential moving average of the weights over training steps |
| **TTA** | test-time augmentation: average predictions over transformed copies of the input |
| **Ensemble** | averaging predictions of several independently trained models |
| **Nodule** | small, roughly round lung lesion (LIDC); under 3 mm, it is marked only as a point |
| **GGO** | ground-glass opacity: hazy lung region typical of COVID-19 (MosMed) |
