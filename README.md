# Aerial Semantic Segmentation Pipeline

An end-to-end PyTorch pipeline for semantic segmentation of aerial imagery, developed as the computer-vision training component of a broader UAV safe-landing research project being prepared for the TÜBİTAK 2209-A program. This work does not imply TÜBİTAK approval or funding.

The current milestone is a working, modular data preparation, training, validation and inference pipeline with a CNN trained from scratch. The baseline is intended to validate the engineering workflow, not to certify landing safety.

## Architecture

![Pipeline architecture](docs/assets/architecture.svg)

| Component | Implementation |
|---|---|
| Data management | Image–mask pairing, CSV label mapping, metadata and manifests |
| Preprocessing | Parallel validation, class statistics, seeded splitting, RGB bit packing and dense NumPy lookup table |
| Caching | SHA-256 fingerprints, local preprocessed NumPy arrays, nearest-neighbor mask resizing |
| Training | PyTorch Dataset/DataLoader, paired random flips, Adam, cross-entropy, optional AMP |
| Optimization | Persistent workers, pinned memory and non-blocking GPU transfers |
| Evaluation | TorchMetrics confusion matrix, per-class IoU, mean IoU and pixel accuracy |
| Experiment tracking | Best/last checkpoints, CSV history, learning curves and local prediction panels |

## Engineering design decisions

The pipeline separates data correctness, model experimentation and runtime performance rather than combining everything into one training script.

| Decision | Rationale and trade-off |
|---|---|
| Modular architecture | Data loading, training and evaluation are independent of the model. New architectures can reuse these components as long as their tensor input/output contract is preserved. |
| Image–mask pairing and validation | Matching file identifiers and checking dimensions and mask formats detects data errors before expensive training. A manifest records image–mask associations and split assignments. |
| Seeded 70/20/10 split | A fixed split supports comparable experiments, with validation reserved for model selection and test data reserved for final evaluation. The split seed does not control all training randomness. |
| RGB bit packing and dense lookup table | Packing RGB colors into 24-bit integers enables vectorized class-ID lookup rather than scanning all pixels separately for each class. The int8 table costs 16 MiB; unknown colors are rejected rather than silently mapped to a valid label. |
| Resolution and interpolation | Resizing reduces computation and activation memory. Area interpolation is used for RGB images, while nearest-neighbor interpolation preserves discrete mask labels. The trade-off is loss of fine detail, especially for small objects. |
| Synchronized augmentation | Both image and mask receive the same random flips, preserving pixel alignment. Augmentation is applied only during training, after deterministic caching. |

## Dataset

[Semantic Drone Dataset — Graz University of Technology](https://ivc.tugraz.at/tu_ivc_researchproj/semantic-drone-dataset)

| Property | Value |
|---|---:|
| Image–mask pairs | 400 |
| Original resolution (W × H) | 6000 × 4000 |
| Label IDs | 24 |
| Training resolution (W × H) | 768 × 512 |
| Train / validation / local test | 280 / 80 / 40 |
| Split seed | 1 |

The local test partition is drawn from the public training collection, not the provider's private benchmark test set. Image-level overlap is checked, but scene-level leakage is not ruled out. A grouped split and final held-out evaluation are planned.

Obtain the dataset from its provider and follow its usage, attribution and redistribution terms. Keep images, masks, derived image arrays and image-based prediction panels local. Only aggregate experiment results and an original architecture diagram are intentionally published here.

## Baseline model

SimpleCNN has 5,880 trainable parameters: two 3 × 3 convolution/ReLU stages (16 and 32 channels) and a 1 × 1 output convolution with 24 logits per pixel. Its theoretical receptive field is 5 × 5 pixels.

Input: `(B, 3, H, W)` → output: `(B, 24, H, W)`. Models following this contract can reuse the training infrastructure.

### Why start with a small CNN?

A shallow CNN is inexpensive to train and makes it easier to diagnose tensor shapes, label encoding, gradients and evaluation before introducing a larger architecture. Its 5 × 5 receptive field limits access to wider spatial context, which motivates future encoder–decoder models such as U-Net.

The model returns raw logits because PyTorch cross-entropy applies log-softmax internally. During evaluation, argmax across the class dimension converts logits into class IDs.

### Recorded experiment

30 epochs, trained from scratch. Results from the saved [training history](docs/assets/history.csv). These are validation results, not test results.

| Metric | First epoch | Best mIoU (epoch 29) | Final epoch (30) |
|---|---:|---:|---:|
| Training loss | 2.2678 | 1.3510 | 1.3647 |
| Validation loss | 2.0743 | 1.3919 | 1.4766 |
| Pixel accuracy | 37.63% | 56.08% | 55.62% |
| Mean IoU | 1.72% | 10.90% | 10.44% |

![Training and validation loss](docs/assets/training_loss.png)

![Validation pixel accuracy and mean IoU](docs/assets/metrics.png)

Mean IoU excludes classes absent from both predictions and targets. The low mIoU is a significant limitation; small and rare objects remain difficult to segment. This baseline is not sufficient for safe-landing decisions.

### Why mIoU and checkpoint selection?

Pixel accuracy can be dominated by frequent background classes, masking poor performance on rare obstacles. IoU measures predicted-versus-actual overlap per class, and mIoU gives included classes equal weight. The confusion matrix accumulates predictions across the entire validation partition rather than averaging batch scores. Validation mIoU selects `best.pt`, while `last.pt` preserves the latest training state even when validation performance decreases. Neither metric alone establishes landing safety.

## Performance engineering

Development measurements on an NVIDIA GeForce RTX 5070 Ti (16 GB), 280 training samples per epoch, 768 × 512 resolution, batch size 2 and the SimpleCNN architecture.

| Configuration | Training epoch (s) | Relative speed |
|---|---:|---:|
| Four workers, repeated decoding | 31.190 | 1.00× |
| Persistent workers | 26.910 | 1.16× |
| Preprocessed dataset cache | 2.115 | 14.75× |
| Pinned memory + non-blocking transfers | 1.263 | 24.70× |
| Optional FP16 AMP | 1.125 | 27.72× |

The first measurement averages all epochs; subsequent values are steady-state estimates excluding startup. These are exploratory training-only benchmarks, not a controlled multi-run benchmark or flight inference timings. Initial cache construction took about 120.86 s, while subsequent lookup took about 0.10 s. AMP had longer startup in the short five-epoch experiment (27.33 s total versus 12.79 s for FP32). FP32 remains the default; AMP should be re-evaluated for larger models.

### Why these optimizations?

Repeated image preparation was the primary bottleneck observed in early experiments, leaving the GPU waiting for data.

- **Persistent workers:** reuse DataLoader processes across epochs to reduce startup overhead, at the cost of keeping worker resources allocated.
- **Disk cache:** decode, resize and encode samples once, then load NumPy arrays on subsequent epochs. This trades disk space and initial preparation time for reduced CPU work. The SHA-256 cache key includes source paths, sizes, modification times, label mapping, split assignments, resolution and cache version; it is not a full source-content hash.
- **Pinned memory and non-blocking transfers:** page-locked host buffers enable efficient host-to-device copies, and non-blocking transfers can reduce host-side waiting. Actual transfer/compute overlap depends on scheduling and hardware.
- **Automatic mixed precision:** FP16 autocasting can reduce activation memory and accelerate supported GPU operations; gradient scaling helps avoid underflow. Short baseline runs did not offset startup costs, so AMP remains optional.

Random flips remain outside the cache so augmentation decisions can vary across epochs.

## Getting started

Python 3.10+ and a compatible PyTorch build are required. CUDA is recommended. Select the appropriate installation command from [PyTorch](https://pytorch.org/get-started/locally/).

```bash
git clone https://github.com/OrkunEren/SemanticImageProcess.git
cd SemanticImageProcess
python -m venv .venv
```

Activate the virtual environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

Install the appropriate PyTorch build first, then the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

Arrange the downloaded public training collection as follows:

```text
DroneImageDataset/
└── Dataset/
    └── training_set/
        ├── images/
        └── gt/
            └── semantic/
                ├── class_dict.csv
                └── label_images/
```

Run from the project root:

```bash
python prepare_dataset.py
python train.py
```

The default training configuration is 30 epochs, batch size 2, four workers, Adam with learning rate 0.001 and FP32. Adjust the model and hyperparameters in `train.py`. The initial preprocessing cache build takes longer than subsequent runs. The best validation-mIoU checkpoint is reloaded to generate local predictions.

## Project layout

```text
src/
├── data/             # Pairing, labels, mask encoding and metadata
├── preprocessing/    # Validation, statistics, splitting and cache
├── models/            # SimpleCNN baseline
└── training/          # DataLoader, training, validation, metrics,
                       # history, checkpointing and visualization
experiment/            # Focused learning experiments
docs/assets/           # Curated aggregate graphs, CSV and architecture
prepare_dataset.py
train.py
requirements.txt
```

Generated local artifacts (ignored by Git to avoid committing regenerable caches, weights and dataset-derived images; selected aggregate results are published separately in `docs/assets/`):

```text
dataset_cache/
outputs/
├── checkpoints/
│   ├── best.pt
│   └── last.pt
├── history/
│   ├── history.csv
│   ├── loss.png
│   └── metrics.png
└── predictions/
```

Checkpoints include model, optimizer and scaler state. The loading helper supports restoring them; automatic resume and RNG-state restoration are not implemented. Dependencies specify minimum versions rather than a fully locked environment.

## Research roadmap

- [x] Modular preprocessing and dataset validation
- [x] Train and evaluate a CNN baseline
- [x] Data loading and GPU transfer optimization
- [x] Checkpoints, experiment history and local visual evaluation
- [ ] U-Net and class-imbalance experiments
- [ ] Scene-aware splitting and final held-out testing
- [ ] Monocular depth estimation
- [ ] Semantic–depth fusion and landing-area selection
- [ ] Simulation and flight-control integration

## Attribution

Developed by Orkun Eren Aydın. Dataset provided by Graz University of Technology: [Semantic Drone Dataset](https://ivc.tugraz.at/tu_ivc_researchproj/semantic-drone-dataset). Dataset rights remain subject to the provider's separate terms.
