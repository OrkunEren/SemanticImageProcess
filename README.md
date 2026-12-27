# UAV Safe Landing Research

An ongoing research project on vision-based safe landing for unmanned aerial vehicles (UAVs). The current implementation is an end-to-end PyTorch pipeline for semantic segmentation of aerial imagery.

The pipeline supports a small CNN and a configurable U-Net, grouped local data, optional Hugging Face imports and checkpoint initialization. Model scores measure segmentation quality. They do not establish landing safety.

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

## Global labels and the active dataset

The active `training.dataset_mode` is `global`. The 23 output IDs run from 0 to 22. `label_pool.yml` defines the output colors, explicit mappings from each native palette, and the remaining compatible coarse labels. The generated `datasets/global/class_dict.csv` is the model vocabulary. The root `class_dict.csv` still decodes the original DroneImageDataset RGB masks. Both checkpoint fields are null for a fresh start.

| Source | Train | Validation | Test | Reserve |
|---|---:|---:|---:|---:|
| DroneImageDataset | 270 | 80 | 50 | 0 |
| MESSI | 295 | 118 | 350 | 1,555 |
| UAVid | 200 | 70 | 150 | 0 |

1. Start with the local `datasets/pairs.csv` catalog and source files. Each photo and raw mask path is relative to `datasets/`. The catalog has 3,138 complete pairs. Keep the 207 unmatched masks out of the catalog. The optional `datasets/review_50.csv` and its reviewed masks in `external_data/` supply the 50 pilot corrections. The original 400 photos live in `datasets/DroneImageDataset/` for this mode.
2. Run `python prepare_dataset.py --prepare-global` to build or verify the global snapshot. This step handles RGB, indexed PNG and grayscale ID masks separately. It writes only derived masks and metadata to `datasets/global/`. It never trains the model. A changed schema or source catalog requires a separate snapshot. Keep the previous snapshot if a run depends on it.
3. `datasets/global/manifest.csv` uses paths relative to `datasets/`. Global masks are single-channel uint8 PNGs in their original resolutions. `summary.json` contains counts per source and split. The test and reserve sets are converted for completeness and excluded from training and validation.
4. Global mode reads 765 training images and 268 validation images on demand. It skips fully ignored patches and computes class weights from the whole training pool. Validation always uses every usable validation patch.
5. Only 255 is ignored. Unlabeled and conflicting pixels in the original RGB source and MESSI background become 255. Output 0 means paved area. Person is 9, vehicle is 11, and building is 7. The frozen review masks use the legacy vocabulary. Their person exclusions stay ignored and reviewed cars join the vehicle label.
6. The eight mergers combine water and pools, vegetation labels, building parts and sheds, fence variants, cars and general vehicles, bicycles and other two-wheelers, tree variants, and miscellaneous objects with UAVid clutter. Source wall maps to building. The ambiguous fence or wall category remains separate.
7. For rough terrain, soft terrain, low vegetation and walking terrain, the grouped loss sums probabilities of compatible labels listed in the schema. Validation credits compatible predictions at those coarse target pixels. The other classes require an exact match. Compare scores within this vocabulary and scoring rule. Older output heads and class snapshots are incompatible.

### Patch sampling

Set `training.patch_sampling` in `config.yml` when starting a run. This option requires `dataset_mode: global` and `input_mode: patch` when enabled.

| Setting | Training patches per epoch | Batches at size 4 | Coverage |
|---|---:|---:|---|
| `true` | 21,080 | 5,270 | Two complementary epochs per pass |
| `false` or absent | 42,160 | 10,540 | All patches every epoch |

Both modes use 750 × 500 pixel windows at the original scale for the current dataset. The 14,772 validation patches are unchanged. With sampling enabled, the loader splits each frame's windows between two epochs, prioritizing balanced counts for person, vehicle and rare classes. It reshuffles after the pair. Each coordinate occurs once per pair of epochs. Neighboring windows can still overlap. A dataset with just one usable window reuses it instead of yielding an empty epoch.

The sampler separates frames and flight sequences within batches when the groups fit. Each worker keeps up to one decoded frame per batch slot in memory. With sampling disabled it reuses one frame at a time. A run can resume deterministically with the same sampling mode, seed and data. A changed mode requires a new run. Epoch counts, validation, learning-rate patience and early stopping remain epoch based. At 50 epochs with sampling enabled, the model sees 25 complete passes. Compare runs by optimizer steps and validation quality.

The live pipeline requires only the current local data. Hub import and the old RGB data workflow below apply to `training.dataset_mode: legacy`. Do not enable the Hub overlay in global mode. Legacy checkpoints require their original label vocabulary.

## Legacy dataset

[Semantic Drone Dataset — Graz University of Technology](https://ivc.tugraz.at/tu_ivc_researchproj/semantic-drone-dataset)

| Property | Value |
|---|---:|
| Image–mask pairs | 400 |
| Original resolution (W × H) | 6000 × 4000 |
| Label IDs | 24 |
| Native patch (W × H) / optional resize | 750 × 500 / 768 × 512 |
| Grouped train / validation / local test | 270 / 80 / 50 |
| Split seed | 1 |

The local test partition comes from the public training collection. Capture times and reviewed links in `src/scene_links.csv` group related photos before splitting. The target proportions are approximate because groups stay together. Use `python prepare_dataset.py --build-scene-links` only when rebuilding the original scene grouping. The command writes the CSV and exits. External imports leave the original split untouched.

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

For legacy mode only, arrange the downloaded public training collection as shown below.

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

From the project root, use `python prepare_dataset.py` to prepare the base data once. The optional import command below operates separately. Only launch `train.py` when you intend to train.

```bash
python prepare_dataset.py --help
```

### Legacy vocabulary and optional Hub imports

In legacy mode the project-root `class_dict.csv` defines every output channel by `id,name,r,g,b`. Keep the existing IDs 0–23 stable. For example, `grass` is always 3, `roof` is 9, `person` is 15 and `car` is 17. Reordering rows preserves these IDs. The original local RGB masks use the global palette. Old run snapshots without an ID column are read in their original row order. Resume and weight initialization check that class IDs, names and colors still agree.

Each `huggingface.sources` entry in `config.yml` needs a separate `class_map`. The key is the **source** pixel value. The value is the **global** integer ID or its exact name. This excerpt from the [SegFly mapping](https://github.com/markus-42/SegFly#semantic-classes) shows how different numbers converge to the same channels.

```yaml
class_map:
  1: 1       # road -> paved-area
  2: 1       # walkway -> paved-area
  6: 3       # grass -> grass (equivalently, 6: grass)
  17: 9      # roof -> roof
```

- A different dataset could use `42: 3` for grass. For color masks use quoted keys such as `"255,22,96": person`. Use a single key format per source. Paletted PNGs retain their indices with an ID map.
- Unmapped pixels receive `255` and are excluded from loss, class weighting and scoring. Entirely ignored images and patches are skipped. The legacy class `0` (`unlabeled`) keeps its original meaning. Local RGB masks still reject unknown colors.
- SegFly provides no separate person class. Its broad vehicle category is left unmapped to avoid incorrectly training the car channel. Verify class definitions, training split, scene independence and license for each new source.

### Import training pairs from Hugging Face in legacy mode

The checked-in configuration keeps imports disabled. For the [SegFly dataset](https://huggingface.co/datasets/markus-42/SegFly) you can first survey the mask columns while leaving `huggingface.enabled` false.

```bash
python prepare_dataset.py --survey-hf
```

This command reads Parquet metadata and mask data, then writes `outputs/hf-survey.json`. The survey estimates class coverage without fetching RGB columns. It excludes ambiguous groups and restricts selection to RGB training scenes 01–05. Its proposed images still need the RGB duplicate check.

- `parquet_shards` sets how many files to probe. `parquet_budget_mib` bounds the requested Parquet bytes per source and invocation, including metadata and any RGB column groups. API calls, HTTP overhead and retries are outside this budget. The import may read whole groups for a single image.
- `scan_limit` bounds candidate rows. `min_labeled_fraction` filters masks with too few mapped pixels. `min_class_fraction` sets the share of all pixels needed to count an image toward a class target. Smaller regions still contribute to training.
- `target_images` sets soft goals by global name. One image can cover several goals. Selection favors missing classes, varied scenes and different class proportions. `max_per_scene` sets a hard cap. The example requests 10 pairs from up to 80 masks, with at most 4 pairs per scene.
- For other Hub datasets use a separate source entry with its own `dataset`, `split`, `max_images`, column names, `filters` and `class_map`. Remove both `parquet_` options. The generic stream uses a row limit and can fetch larger blocks. Mask-only surveys require SegFly Parquet settings for every entry. Optional `subset` selects a dataset configuration. Pin `revision` to reuse the same source version.

When ready, set `huggingface.enabled` to `true` and run the import explicitly.

```bash
python prepare_dataset.py --import-hf
```

The importer checks exact RGB duplicates across the incoming sources. If configured, `near_duplicate_similarity` also filters visually similar thumbnails using a correlation threshold. That check is approximate. It does not compare against the original local split. If any source falls short of `max_images`, the partial collection is discarded.

A successful import writes images, single-channel global-ID PNG masks, a manifest, `import.json` and `selection.json` under `external_data/<settings-id>/`. The report includes class counts, scene distribution, skipped samples and unmet goals. Identical configurations reuse the snapshot offline. Training reads this local snapshot only. The original validation and test sets and base cache stay separate. Start a new run for changed training data, using `init_checkpoint` to reuse compatible weights.

### Choose a model and training settings

Edit these fields in the existing `training` section of `config.yml` before launching the [dashboard](docs/dashboard.md) or running `python train.py --headless`.

```yaml
training:
  model: UNet
  base_channels: 16
  batch_size: 2
  use_amp: false
  resume_run: null
  init_checkpoint: null
```

- `base_channels` sets the width of the first U-Net block. Channels double at each encoder level. Use a positive multiple of 8 for GroupNorm. The active 23-class U-Net at width 32 has 7,763,767 trainable parameters. With 24 legacy classes, widths 16 and 32 have 1,942,968 and 7,763,800 trainable parameters respectively. SimpleCNN ignores this setting.
- `batch_size` controls samples per batch for both training and validation. In patch mode each sample is one patch. `use_amp: true` enables FP16 mixed precision on CUDA. CPU runs use FP32.
- `resume_run: null` starts a separate run under `outputs/runs/`. To resume, use the quoted run folder name, restore its original model and width, and set `epochs` to the total target. Earlier U-Net runs without a width use 32.
- **New data**. Set `resume_run: null`, set `init_checkpoint` to the old `outputs/runs/<run>/checkpoints/best.pt`, and keep its model width and class order. This copies model weights into a fresh run with a new optimizer, schedule and history. For a five-epoch trial set `epochs: 5` and choose the new learning rate before launching. Setting both checkpoint options to null starts from scratch.
- **More epochs on the same data**. Set `init_checkpoint: null`, point `resume_run` at the new run and change `epochs` from 5 to 10 for five additional epochs. Changed sources require a new run. Launch with `python train.py` or `python train.py --headless` only when ready.
- A change in width requires a new run. You can change batch size and AMP at an epoch boundary by stopping and resuming. Each change is logged and can affect the learning trajectory. For direct width comparisons keep both settings fixed.

Only legacy mode builds the preprocessed array cache. The best validation-mIoU checkpoint is reloaded to generate local predictions.

## Project layout

```text
prepare_dataset.py     # Base preparation, scene links and optional Hub import
train.py               # Training steps, schedule, checkpointing and run lifecycle
src/
├── config.py          # YAML validation and logging
├── data_io.py         # Pairing, palettes, splits, manifests and Hub import
├── label_pool.py      # Global IDs, source validation and unified local masks
├── dataset.py         # Cache, patches, augmentation, sampling and class weights
├── model.py           # SimpleCNN, U-Net and checkpoint compatibility
├── evaluation.py      # Validation, metrics, history and predictions
├── dashboard.py       # Qt panel and training worker
└── scene_links.csv    # Reviewed groups for the original collection
docs/assets/           # Curated aggregate graphs, CSV and architecture
tests/                 # python -m unittest discover -s tests
requirements.txt
```

Generated local artifacts (ignored by Git to avoid committing regenerable caches, weights and dataset-derived images; selected aggregate results are published separately in `docs/assets/`):

```text
datasets/global/
dataset_cache/
external_data/
outputs/runs/<run>/
├── checkpoints/
│   ├── best.pt
│   └── last.pt
├── history/
│   ├── history.csv
│   ├── loss.png
│   └── metrics.png
└── predictions/
```

Each run stores its configuration, training history and `checkpoints/{best,last}.pt`. Training resumes from `last.pt` with the optimizer, scheduler and history. The gradient scaler is restored when both runs use AMP. When enabling AMP after FP32, a fresh scaler is initialized. Dependencies specify minimum versions rather than a fully locked environment.

## Research roadmap

- [x] Modular preprocessing and dataset validation
- [x] Train and evaluate a CNN baseline
- [x] Data loading and GPU transfer optimization
- [x] Checkpoints, experiment history and local visual evaluation
- [x] U-Net, class weighting and scene-aware splitting
- [x] Configurable Hugging Face imports and weight initialization
- [ ] Final held-out testing
- [ ] Monocular depth estimation
- [ ] Semantic–depth fusion and landing-area selection
- [ ] Simulation and flight-control integration

## Attribution

Developed by Orkun Eren Aydın. Dataset provided by Graz University of Technology: [Semantic Drone Dataset](https://ivc.tugraz.at/tu_ivc_researchproj/semantic-drone-dataset). Dataset rights remain subject to the provider's separate terms.
