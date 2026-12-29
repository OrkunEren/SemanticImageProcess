# Training and experiment reference

For a single prediction, see the [SegFly demo](../README.md#run-the-demo). Run commands from the repository root. The D16, standard and SimpleCNN sections document earlier experiments with different labels and scoring rules.

## Local dataset archives

The current SegFly v4 run and the demo use the files in the project. Older datasets
are in the separate `SemanticImageProcess-veri-arsivi` folder. See its `OKU.md` for
checksums and restore instructions. Restoring a dataset does not select it for training.

| Older workflow | Restore from |
|---|---|
| B49 training on `d10_b_roof_v2` | `B49-V2.zip` into the project root |
| Reviewed v3 masks or the 39-class snapshot | The corresponding directory from `Etiket-arsivi.zip` |
| Original bounding boxes and annotations | `Eski-DroneImageDataset.zip` |
| 50-image pilot | Only `images/` and `original_masks/` from `Pilot-50.zip`. The reviewed masks remain in the project. |

## Setup

Python 3.10+ and a compatible PyTorch build are required. CUDA is recommended. Select the appropriate installation command from [PyTorch](https://pytorch.org/get-started/locally/).

```bash
git clone https://github.com/OrkunEren/SemanticImageProcess.git
cd SemanticImageProcess
python -m venv .venv
```

Activate the virtual environment for your shell.

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

After installing PyTorch, install the remaining dependencies.

```bash
python -m pip install -r requirements.txt
```

Use the same Python interpreter in PyCharm. Git excludes local images, weights and training runs. Inference requires the selected B checkpoint and an image. Training also needs the dataset snapshot and any checkpoints named in the training configuration.

## SegFly v4 checkpoint

`predict_b.py` defaults to `outputs/checkpoints/B49_FT09.pt`, a copy of `outputs/runs/20261228_103436_061843/checkpoints/epoch_009.pt` from the SegFly v4 fine-tuning run. The model path is relative to the project root, independent of training and the current working directory.

The demo copy and the original epoch 9 file have the same SHA-256 digest, `5f975faaffb9e077f42c90644155cd99c96963fb0941c3d66ae2298491531ff5`. `outputs/checkpoints/B44.pt` is reserved for baseline evaluation.

Use `--checkpoint path/to/model.pt` to select another B model for one invocation. From Python, call `predict_files(images=[Path("photo.jpg")], device=device)` to use the same default. The console and `prediction.json` identify the model and epoch.

Pass more image paths to process multiple files with distinct stems. Use `--cpu` to keep the GPU free or `--batch-size 1` to reduce memory. Each invocation creates a new folder under `outputs/predictions` unless `--output` names another new directory. The `semantic` and `decision` folders contain full-resolution uint8 label IDs. `preview` contains their colour versions. The order of labels and the inference settings are recorded in `prediction.json`. Keep these outputs local.

### Inference grid

Saved examples and `predict_b.py` use native 500 × 750 tiles with a 250 × 375 stride. They blend FP32 softmax probabilities with a separable Hann window before choosing either the semantic class or the highest-probability landing group. The outer half of a window stays at unit weight where no neighbour exists. A final tile shifts inward to cover any remainder. Small images are edge-padded and cropped back to the input shape.

The training grid, epoch validation and B44 comparison metrics keep their original sampling. Only the selected preview frames get the extra prediction pass. The comparison table and the saved examples therefore use different grids.

## B training

Check `training.resume_run` in `configs/config.yml` before starting the [dashboard](dashboard.md). Use `configs/logging.yml` for logging settings. Label mappings and scene groups live in `configs/label_pool.yml`, `configs/class_dict.csv` and `configs/scene_links.csv`.

Run the root `train.py` in PyCharm. With `taxonomy: d10_b` and `training.resume_run` set, the dashboard automatically continues from the selected run's `checkpoints/last.pt`, restoring the optimizer, scheduler and epoch history. New B runs wait for **Başlat**. The explicit `--headless` option starts training immediately. B uses a 32-channel U-Net, 10 semantic outputs, and three decision groups. D09 roof is a landing candidate. Broader building labels remain conditional. ID 255 is excluded from weighted cross entropy and Dice.

The original photographs and verified masks from `training.b_dataset` are sliced at native resolution. The compact `patch_index.npz` stores sampling information for the fixed training split. It supplies no target labels. Each epoch selects 16,864 ordinary and 4,216 pixel-aware patches for 5,270 batches of four. In `d10_b_segfly_v4`, the mix is 60% base, 30% SegFly and 10% reviewed MESSI crops. SegFly is training-only. The regular validation grid has 12,672 patches (3,168 batches) for v4 and 14,772 (3,693 batches) for `d10_b_roof_v2`. Overlapping predictions are combined before each native pixel is scored once.

The three-decision validation mIoU controls checkpoint selection, ReduceLROnPlateau and early stopping. False Safe Rate is the proportion of non-landable pixels predicted as candidates. Landing Recall is the proportion of ground-truth candidates recovered. Each run in `outputs/runs` saves its own settings, logs, history, best, last and numbered epoch checkpoints. After normal completion or early stopping, the selected model and `outputs/checkpoints/B44.pt` are scored on identical validation and test patches. See `comparison.md` and `comparison.json` in the run folder. Manual stop saves the current epoch before exiting.

The best B checkpoint also writes examples under `predictions/validation` and `predictions/test`. The setting `prediction_samples` gives the number of source frames per split. Each `sample_NNN.png` compares the photograph, 10-class reference and prediction. The matching `landing_NNN.png` shows the three landing states. Black in a reference mask marks ignored pixels. Open `comparison.md` in Markdown preview to see the results with the loss and metric charts.

### Local training outputs

Preserve these files when continuing a run. Curated aggregate results live in `docs/assets/`.

```text
datasets/d10_b_segfly_v4/
datasets/global/
dataset_cache/
external_data/
outputs/checkpoints/
outputs/predictions/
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

Each run stores its configuration, training history and `checkpoints/{best,last}.pt`. Training resumes from `last.pt` with the optimizer, history and any active scheduler. The gradient scaler is restored when both runs use FP16. Switching from FP32 or BF16 to FP16 initializes a fresh scaler. The dependency list allows a range of package versions.

## Historical D16 settings

The D16 configuration selects a 32-channel U-Net with 16 output channels. D16 is the output vocabulary and training objective. The same U-Net implementation also supports older vocabularies.

| Read in this order | What to look for |
|---|---|
| `train.py` → `run_training` | Select data, build the network, restore state and run each epoch |
| `src/dataset.py` → `build_global_dataloaders` | Pair source masks with RGB patches and select each epoch's coordinates |
| `src/model.py` → `UNet.forward` | Downsample, restore detail through skip connections and crop to the input size |
| `src/d16.py` → `SOURCE_MAP` and `D16Loss.components` | Translate source IDs and calculate the three losses in FP32 |
| `src/evaluation.py` → `_validate_d16` | Stitch probabilities at the original resolution and count each pixel once |

For a batch of four, input `(4, 3, 500, 750)` produces logits `(4, 16, 500, 750)`. Channels 0–14 share a softmax. Channel 15 uses an independent sigmoid for rough terrain, supervised on labeled MESSI pixels. The semantic output IDs are listed below.

| ID | Class | ID | Class | ID | Class |
|---:|---|---:|---|---:|---|
| 0 | paved / transport / walking | 5 | structure | 10 | small vehicle |
| 1 | natural ground | 6 | barrier | 11 | tree |
| 2 | water / pool | 7 | person | 12 | marker |
| 3 | rock | 8 | dog | 13 | other obstacle |
| 4 | other plants | 9 | vehicle | 14 | pole |

The objective is `0.5 × weighted grouped CE + 0.5 × Dice + 0.2 × auxiliary BCE`.

- Grouped CE sums the probabilities of compatible labels for a partial annotation. A wall, for example, may be a structure or barrier. Partial pixels have weight 0.5. Exact class weights use the training split only.
- Dice uses exact pixels and averages classes present in the batch. MESSI label 7 trains the rough-terrain output. Ignore value 255 contributes to none of the losses.
- D16 validation mIoU averages semantic classes with exact ground-truth support. Partial labels are excluded. The last row in the panel reports rough-terrain IoU separately. The log records loss components and the checkpoint stores per-class scores and the confusion matrix.

### D16 training example

This example describes an earlier D16 run. Review the `training` section of `configs/config.yml` before launching `python train.py`. The `--headless` option starts training immediately.

```yaml
training:
  dataset_mode: global
  taxonomy: d16
  input_mode: patch
  model: UNet
  base_channels: 32
  batch_size: 4
  use_amp: true
  amp_dtype: bf16
  learning_rate: 0.001
  epochs: 6
  resume_run: null
  resume_checkpoint: null
  init_checkpoint: null
```

Set at most one of the three starting options. Leave all three null to start a fresh model. `epochs` is the total target, including completed epochs.

| Option | Value | Effect |
|---|---|---|
| `resume_run` | Folder name under `outputs/runs` | Continue that run from `last.pt` after checking its configuration and dataset fingerprint. |
| `resume_checkpoint` | Path to a completed D16 `.pt` file | Restore model, Adam and history in a new folder. An adjacent `best.pt` is kept if it matches the history. Otherwise the selected epoch is the starting best. |
| `init_checkpoint` | Compatible weights file | Start at epoch 1 with transferred weights and a fresh optimizer and history. |

For example, continuing a completed sixth epoch for two more requires `epochs: 8`. Use a complete `last.pt` for continuation. For snapshots from the experimental D16 runner, keep the matching `epoch-XX.json` beside the checkpoints directory to display class IoUs immediately. The project loader can dispatch patches and random augmentations in a different order from the experimental runner.

D16 requires global patches and U-Net. Adam uses a fixed rate, which must match when restoring its state. Standard mode uses ReduceLROnPlateau, supports SimpleCNN and U-Net, and also handles the original legacy dataset. Keep the same vocabulary and model width for transfers. Older configuration files without `taxonomy` select standard mode. Only legacy mode builds the preprocessed array cache.

## Historical global dataset and sampling

D16 and the 23-class option use `training.dataset_mode: global`. The 23 IDs in `configs/label_pool.yml` and `datasets/global/class_dict.csv` organize the local pool and patch sampling. D16 also reads the original masks, since some labels merged by the 23-ID pool need different treatment. It preserves reviewed person exclusions. `configs/class_dict.csv` decodes original DroneImageDataset colors.

| Source | Train | Validation | Test | Reserve |
|---|---:|---:|---:|---:|
| DroneImageDataset | 270 | 80 | 50 | 0 |
| MESSI | 295 | 118 | 350 | 1,555 |
| UAVid | 200 | 70 | 150 | 0 |

1. Start with the local `datasets/pairs.csv` catalog and source files. Each photo and raw mask path is relative to `datasets/`. The catalog has 3,138 complete pairs. Keep the 207 unmatched masks out of the catalog. The optional `datasets/review_50.csv` and its reviewed masks in `external_data/` supply the 50 pilot corrections. The original 400 photos live in `datasets/DroneImageDataset/` for this mode.
2. Run `python prepare_dataset.py --prepare-global` to build or verify the global snapshot. This step handles RGB, indexed PNG and grayscale ID masks separately. It writes only derived masks and metadata to `datasets/global/`. It never trains the model. A changed schema or source catalog requires a separate snapshot. Keep the previous snapshot if a run depends on it.
3. `datasets/global/manifest.csv` uses paths relative to `datasets/`. Global masks are single-channel uint8 PNGs in their original resolutions. `summary.json` contains counts per source and split. The test and reserve sets are converted for completeness and excluded from training and validation.
4. Global mode reads 765 training images and 268 validation images on demand. It skips fully ignored training patches and computes weights from training data only. D16 keeps the complete validation grid, including void tiles, for full-frame stitching.

### Standard 23-class option

Use `training.taxonomy: standard` with the same global dataset for the previous 23-channel network. In that mode, 0 is paved area, 7 is building, 9 is person and 11 is vehicle. The ignore value is 255. The grouped loss and validation both use compatible labels for rough terrain, soft terrain, low vegetation and walking terrain. The two modes use different model heads and scoring rules. Keep separate checkpoints and compare results within each mode.

### Patch sampling

Set `training.patch_sampling` in `configs/config.yml` for global native patches. All three modes use 750 × 500 windows at the original scale. Validation still evaluates all 14,772 usable patches. Sampling leaves the class weights computed from the full training pool unchanged.

| Selection | Patches per epoch | Batches at size 4 | Coverage |
|---|---:|---:|---|
| `patch_sampling: false` | 42,160 | 10,540 | Every epoch |
| `patch_sampling: true` and `class_aware_fraction: 0` | 21,080 | 5,270 | One complete two-epoch cycle |
| `patch_sampling: true` and `class_aware_fraction: 0.10` | 21,080 | 5,270 | Two consecutive complete cycles |

Each cycle starts with two complementary halves balanced across images, people, vehicles and rare classes. With a positive fraction, each epoch can borrow up to that fraction of its slots from the opposite half. At 0.10 the limit is 2,108 slots per epoch. Set `sampling_classes` to exact global names from `configs/label_pool.yml`. The sampler takes turns across classes, favoring patches with more target pixels. A patch with multiple targets occupies one slot. Coarse annotations cannot nominate a patch on behalf of a child class.

A borrowed patch replaces one without any selected class, person or vehicle. The sampler prefers a replacement from the same frame and retains at least one patch from each represented frame. Only one of two fixed sets may be left out in each cycle, and the sets alternate. With a stable seed and settings, this covers every patch over two full cycles. Each coordinate appears at most once per epoch. Neighboring windows may overlap.

The loader mixes frames and flight sequences across batches and keeps up to one decoded frame per batch slot per worker. A resumed epoch reproduces the same selection given identical data, settings and seed. The fraction and targets can change at resume. For full-cycle comparisons, change them after an even epoch. Changing `patch_sampling` requires a new run. Older configurations without a fraction use the original schedule.

Hub import and the old RGB data workflow below apply to `training.dataset_mode: legacy`. Do not enable the Hub overlay in global mode. Legacy checkpoints require their original label vocabulary.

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

The local test partition comes from the public training collection. Capture times and reviewed links in `configs/scene_links.csv` group related photos before splitting. The target proportions are approximate because groups stay together. Use `python prepare_dataset.py --build-scene-links` only when rebuilding the original scene grouping. The command writes the CSV and exits. External imports leave the original split untouched.

Obtain the dataset from its provider and follow its usage, attribution and redistribution terms. Keep images, masks, derived image arrays and image-based prediction panels local. Only aggregate experiment results and an original architecture diagram are intentionally published here.

### Preparing the legacy dataset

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

In legacy mode `configs/class_dict.csv` defines every output channel by `id,name,r,g,b`. Keep the existing IDs 0–23 stable. For example, `grass` is always 3, `roof` is 9, `person` is 15 and `car` is 17. Reordering rows preserves these IDs. The original local RGB masks use the global palette. Old run snapshots without an ID column are read in their original row order. Resume and weight initialization check that class IDs, names and colors still agree.

Each `huggingface.sources` entry in `configs/config.yml` needs a separate `class_map`. The key is the **source** pixel value. The value is the **global** integer ID or its exact name. This excerpt from the [SegFly mapping](https://github.com/markus-42/SegFly#semantic-classes) shows how different numbers converge to the same channels.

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

## Historical baseline architecture

The original baseline used the following pipeline.

![Pipeline architecture](assets/architecture.svg)

| Component | Implementation |
|---|---|
| Data management | Image–mask pairing, CSV label mapping, metadata and manifests |
| Preprocessing | Parallel validation, class statistics, seeded splitting, RGB bit packing and dense NumPy lookup table |
| Caching | SHA-256 fingerprints, local preprocessed NumPy arrays, nearest-neighbor mask resizing |
| Training | PyTorch Dataset/DataLoader, paired random flips, Adam, configurable supervision, optional AMP |
| Optimization | Persistent workers, pinned memory and non-blocking GPU transfers |
| Evaluation | `torch.bincount` confusion matrix, per-class IoU, mean IoU and pixel accuracy |
| Experiment tracking | Best/last checkpoints, CSV history, learning curves and local prediction panels |

### Engineering design decisions

The pipeline separates data validation, model experiments and runtime optimizations.

| Decision | Rationale and trade-off |
|---|---|
| Modular architecture | Data loading, training and evaluation are independent of the model. New architectures can reuse these components as long as their tensor input/output contract is preserved. |
| Image–mask pairing and validation | Matching file identifiers and checking dimensions and mask formats detects data errors before expensive training. A manifest records image–mask associations and split assignments. |
| Legacy seeded 70/20/10 split | A fixed split supports comparable experiments, with validation reserved for model selection and test data reserved for final evaluation. The split seed does not control all training randomness. |
| RGB bit packing and dense lookup table | Packing RGB colors into 24-bit integers enables vectorized class-ID lookup. The int8 table costs 16 MiB and rejects unknown colours. |
| Resolution and interpolation | Resizing reduces computation and activation memory. Area interpolation is used for RGB images, while nearest-neighbor interpolation preserves discrete mask labels. The trade-off is loss of fine detail, especially for small objects. |
| Synchronized augmentation | Both image and mask receive the same random flips, preserving pixel alignment. Augmentation is applied only during training, after deterministic caching. |

## Historical SimpleCNN baseline

SimpleCNN has 5,880 trainable parameters across two 3 × 3 convolution/ReLU stages (16 and 32 channels) and a 1 × 1 output convolution with 24 logits per pixel. Its theoretical receptive field is 5 × 5 pixels.

Input tensors of shape `(B, 3, H, W)` produce logits of shape `(B, 24, H, W)`. Models following this contract can reuse the training infrastructure.

### Why start with a small CNN?

A shallow CNN is inexpensive to train and makes it easier to diagnose tensor shapes, label encoding, gradients and evaluation before introducing a larger architecture. Its 5 × 5 receptive field limits access to wider spatial context, which motivated the move to U-Net.

The model returns raw logits because PyTorch cross-entropy applies log-softmax internally. During evaluation, argmax across the class dimension converts logits into class IDs.

### Recorded experiment

30 epochs, trained from scratch. Results from the saved [training history](assets/history.csv). All scores below use the validation split.

| Metric | First epoch | Best mIoU (epoch 29) | Final epoch (30) |
|---|---:|---:|---:|
| Training loss | 2.2678 | 1.3510 | 1.3647 |
| Validation loss | 2.0743 | 1.3919 | 1.4766 |
| Pixel accuracy | 37.63% | 56.08% | 55.62% |
| Mean IoU | 1.72% | 10.90% | 10.44% |

![Training and validation loss](assets/training_loss.png)

![Validation pixel accuracy and mean IoU](assets/metrics.png)

Mean IoU excludes classes absent from both predictions and targets. The low mIoU is a significant limitation. Small and rare objects remain difficult to segment. This baseline is not sufficient for safe-landing decisions.

### Why mIoU and checkpoint selection?

Pixel accuracy can be dominated by frequent background classes, masking poor performance on rare obstacles. IoU measures predicted-versus-actual overlap per class, and mIoU gives included classes equal weight. The confusion matrix accumulates predictions across the entire validation partition before computing scores. Validation mIoU selects `best.pt`, while `last.pt` preserves the latest training state even when validation performance decreases. Neither metric alone establishes landing safety.

## Historical SimpleCNN performance measurements

Development measurements on an NVIDIA GeForce RTX 5070 Ti (16 GB), 280 training samples per epoch, 768 × 512 resolution, batch size 2 and the SimpleCNN architecture.

| Configuration | Training epoch (s) | Relative speed |
|---|---:|---:|
| Four workers, repeated decoding | 31.190 | 1.00× |
| Persistent workers | 26.910 | 1.16× |
| Preprocessed dataset cache | 2.115 | 14.75× |
| Pinned memory + non-blocking transfers | 1.263 | 24.70× |
| Optional FP16 AMP | 1.125 | 27.72× |

The first measurement averages all epochs. Subsequent values are steady-state estimates excluding startup. These are exploratory training-only benchmarks. They do not measure inference in flight or variability across runs. Initial cache construction took about 120.86 s, while subsequent lookup took about 0.10 s. AMP had longer startup in the short five-epoch experiment (27.33 s total versus 12.79 s for FP32). These figures apply to the SimpleCNN benchmark. Check the active training settings for other models.

### Why these optimizations?

Repeated image preparation was the primary bottleneck observed in early experiments, leaving the GPU waiting for data.

- **Persistent workers** reuse DataLoader processes across epochs to reduce startup overhead, at the cost of keeping worker resources allocated.
- The **disk cache** stores preprocessed samples as NumPy arrays. Later epochs skip decoding, resizing and encoding. This trades disk space and initial preparation time for reduced CPU work. The SHA-256 cache key includes source paths, sizes, modification times, label mapping, split assignments, resolution and cache version. It does not hash the full source content.
- **Pinned memory and non-blocking transfers** can speed up host-to-device copies and reduce host-side waiting. Actual transfer/compute overlap depends on scheduling and hardware.
- **Automatic mixed precision** uses CUDA autocasting with the selected precision during training, validation and prediction. Gradient scaling is enabled only for FP16.

Random flips remain outside the cache so augmentation decisions can vary across epochs.

## Historical research roadmap

- [x] Modular preprocessing and dataset validation
- [x] Train and evaluate a CNN baseline
- [x] Data loading and GPU transfer optimization
- [x] Checkpoints, experiment history and local visual evaluation
- [x] U-Net, class weighting and scene-aware splitting
- [x] Configurable Hugging Face imports and weight initialization
- [x] D16 semantic supervision and auxiliary rough-terrain prediction
- [ ] Final held-out testing
- [ ] Monocular depth estimation
- [ ] Semantic–depth fusion and landing-area selection
- [ ] Simulation and flight-control integration

## Attribution

Developed by Orkun Eren Aydın. Graz University of Technology provided the [Semantic Drone Dataset](https://ivc.tugraz.at/tu_ivc_researchproj/semantic-drone-dataset). Dataset rights remain subject to the provider's separate terms.
