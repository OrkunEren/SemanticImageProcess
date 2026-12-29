"""Cache image pairs and feed batches to PyTorch. No downloads or training on import."""
import csv
import hashlib
import io
import json
import logging
import random
import shutil
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, RandomSampler, get_worker_info

from . import sampling
from .d16 import SOURCE_MAP
from .data_io import (
    IGNORE_INDEX, NATIVE_OFFSETS, MaskEncoder, code, global_labels, is_external, load_pair, offsets,
    weights_from_counts,
)
from .label_pool import SOURCES

logger = logging.getLogger("segmentation.dataset")
CACHE_VERSION = 1
Samples = dict[str, list[tuple[Path, Path]]]


def get_cache_fingerprint(samples: Samples, color_to_id: dict, image_size: tuple[int, int],
                          patch_mode: bool = False) -> str:
    """Keep existing fingerprints compatible with saved models and on-disk caches."""
    sources = []
    for split, pairs in sorted(samples.items()):
        for image, mask in pairs:
            image_stat, mask_stat = image.stat(), mask.stat()
            sources.append({
                "split": split,
                "image": str(image.resolve()),
                "image_size": image_stat.st_size,
                "image_mtime": image_stat.st_mtime_ns,
                "mask": str(mask.resolve()),
                "mask_size": mask_stat.st_size,
                "mask_mtime": mask_stat.st_mtime_ns,
            })
    data = dict(version=CACHE_VERSION, image_size=image_size,
                color_to_id=sorted(color_to_id.items()), source_files=sources)
    if patch_mode:
        data["native_patch_version"] = 1
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode("utf-8")).hexdigest()


def patch_plan(samples: Samples, size):
    height, width = size
    seen = set()
    for split, pairs in samples.items():
        for image, mask in pairs:
            if image.stem != mask.stem or image.stem in seen:
                raise ValueError(f"Repeated or mismatched source: {image}, {mask}")
            seen.add(image.stem)
            with Image.open(image) as rgb, Image.open(mask) as labels:
                if rgb.size != labels.size:
                    raise ValueError(f"Image/mask size mismatch: {image}")
                w, h = rgb.size
            yield split, image, mask, offsets(h, height), offsets(w, width)


def _cache_paths(directory, split, prefix):
    folder = directory / split
    return folder / f"{prefix}_image.npy", folder / f"{prefix}_mask.npy"


def _cache_hit(directory, planned):
    """Older completion markers are empty. New ones can list intentionally omitted tiles."""
    marker = directory / "complete"
    if not marker.is_file():
        return None
    skipped = set(marker.read_text(encoding="utf-8").splitlines())
    result = {split: [] for split in planned}
    for split, pairs in planned.items():
        for image_file, mask_file in pairs:
            if f"{split}/{mask_file.name}" in skipped:
                continue
            if not image_file.is_file() or not mask_file.is_file():
                return None
            result[split].append((image_file, mask_file))
    logger.info("Dataset cache hit: %s", directory)
    return result


def _save_pair(paths, image, labels, skipped):
    """Ignore fully unlabelled samples to keep mean cross entropy finite."""
    image_file, mask_file = paths
    if np.all(labels == IGNORE_INDEX):
        skipped.append(f"{mask_file.parent.name}/{mask_file.name}")
        return False
    np.save(image_file, np.ascontiguousarray(image), allow_pickle=False)
    np.save(mask_file, labels, allow_pickle=False)
    return True


def _complete(directory, skipped):
    marker = directory / "complete"
    tmp = marker.with_suffix(".tmp")
    tmp.write_text("\n".join(skipped), encoding="utf-8")
    tmp.replace(marker)
    if skipped:
        logger.info("Skipped %d samples without mapped pixels", len(skipped))


def build_patch_cache(samples: Samples, color_to_id: dict, directory: Path, size) -> Samples:
    height, width = size
    plan = list(patch_plan(samples, size))
    index = directory / "patches.csv"
    planned = {split: [] for split in samples}
    for split, source, _, ys, xs in plan:
        planned[split].extend(_cache_paths(directory, split, f"{source.stem}_{y}_{x}")
                              for y in ys for x in xs)
    if index.is_file():
        cached = _cache_hit(directory, planned)
        if cached is not None:
            return cached

    directory.mkdir(parents=True, exist_ok=True)
    for split in samples:
        (directory / split).mkdir(exist_ok=True)
    (directory / "complete").unlink(missing_ok=True)
    count = sum(map(len, planned.values()))
    logger.info("Native patches: %d pairs, %d x %d", count, height, width)
    if shutil.disk_usage(directory).free < count * (height * width * 4 + 8192):
        raise OSError("Insufficient disk space for native patch cache")

    encoder = MaskEncoder(color_to_id)
    result = {split: [] for split in samples}
    paths = {split: iter(pairs) for split, pairs in planned.items()}
    skipped = []
    with index.open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "source_id", "y", "x", "height", "width", "image", "mask"])
        for i, (split, source, mask, ys, xs) in enumerate(plan, 1):
            rgb, labels = load_pair(source, mask)
            external = is_external(mask)
            for y in ys:
                for x in xs:
                    roi = np.s_[y:y + height, x:x + width]
                    pair = next(paths[split])
                    ids = encoder.encode(labels[roi], allow_ignore=external)
                    if _save_pair(pair, rgb[roi], ids, skipped):
                        result[split].append(pair)
                        writer.writerow([split, source.stem, y, x, height, width,
                                         pair[0].name, pair[1].name])
            if i % 10 == 0:
                logger.info("Patch sources cached: %d/%d", i, len(plan))
    _complete(directory, skipped)
    return result


def prepare_sample(image_path, mask_path, mask_encoder, image_size):
    image, mask = load_pair(image_path, mask_path)
    height, width = image_size
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    return image, mask_encoder.encode(mask, allow_ignore=is_external(mask_path))


def _cache_samples(samples, color_to_id, cache_root, image_size, patch_mode):
    fingerprint = get_cache_fingerprint(samples, color_to_id, image_size, patch_mode)
    if patch_mode:
        return build_patch_cache(samples, color_to_id, cache_root / f"patch_{fingerprint}", image_size)
    height, width = image_size
    directory = cache_root / f"{height}x{width}_{fingerprint}"
    planned = {
        split: [_cache_paths(directory, split, f"{i:04d}") for i in range(len(pairs))]
        for split, pairs in samples.items()
    }
    cached = _cache_hit(directory, planned)
    if cached is not None:
        return cached

    (directory / "complete").unlink(missing_ok=True)
    encoder = MaskEncoder(color_to_id)
    result = {split: [] for split in samples}
    skipped = []
    for split, pairs in samples.items():
        (directory / split).mkdir(parents=True, exist_ok=True)
        for (image, mask), pair in zip(pairs, planned[split], strict=True):
            rgb, labels = prepare_sample(image, mask, encoder, image_size)
            if _save_pair(pair, rgb, labels, skipped):
                result[split].append(pair)
    _complete(directory, skipped)
    return result


def build_dataset_cache(samples: Samples, color_to_id: dict, cache_root: Path,
                        image_size: tuple[int, int] = (512, 768),
                        patch_mode: bool = False) -> Samples:
    """Reuse the base cache across imports. The checkpoint still checks the combined fingerprint."""
    local = {split: [] for split in samples}
    external = []
    for split, pairs in samples.items():
        for image, mask in pairs:
            if is_external(mask):
                if split != "train":
                    raise ValueError(f"External data must be train-only: {mask}")
                external.append((image, mask))
            else:
                local[split].append((image, mask))

    result = _cache_samples(local, color_to_id, cache_root, image_size, patch_mode)
    if external:
        extra = _cache_samples({"train": external}, color_to_id, cache_root, image_size, patch_mode)
        if not extra["train"]:
            raise ValueError("No usable external samples after masking. Check the label map and input size.")
        logger.info("Added %d external training samples", len(extra["train"]))
        result["train"].extend(extra["train"])
    return result


def _rotate_and_crop(image, mask):
    """Preserve the source if a crop or nearest-neighbor resize loses all labelled pixels."""
    h, w = mask.shape
    original = image, mask
    if random.random() < 0.5:
        turns = random.choice((1, 3))
        image, mask = np.rot90(image, turns), np.rot90(mask, turns)

    height, width = mask.shape
    scale = min(height / h, width / w) * random.uniform(0.85, 1.0)
    ch, cw = max(1, round(h * scale)), max(1, round(w * scale))
    y, x = random.randint(0, height - ch), random.randint(0, width - cw)
    crop = np.s_[y:y + ch, x:x + cw]
    resized = cv2.resize(mask[crop].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    if np.all(resized == IGNORE_INDEX):
        return original
    return cv2.resize(image[crop], (w, h), interpolation=cv2.INTER_LINEAR), resized


class SegmentationDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, Path]], augment: bool = False,
                 native_patches: bool = False):
        self._samples = samples
        self._augment = augment
        self._native_patches = native_patches
        self._epoch_seed = None

    def __len__(self):
        return len(self._samples)

    def _load(self, index):
        image_path, mask_path = self._samples[index]
        return np.load(image_path, allow_pickle=False), np.load(mask_path, allow_pickle=False)

    def __getitem__(self, index: int | tuple[int, int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(index, tuple):
            index, base, epoch_seed = index
            if self._epoch_seed != epoch_seed:
                worker = get_worker_info()
                # Augmentations use Python random. Reset once per epoch per worker.
                random.seed(base + worker.id if worker else epoch_seed)
                self._epoch_seed = epoch_seed

        image, mask = self._load(index)
        if self._augment:
            for axis in (1, 0):
                if random.random() < 0.5:
                    image, mask = np.flip(image, axis=axis), np.flip(mask, axis=axis)
            if not self._native_patches:
                image, mask = _rotate_and_crop(image, mask)
            gain = random.uniform(0.85, 1.15)
            image = np.clip(image.astype(np.float32) * gain, 0, 255).astype(np.uint8)

        pixels = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float()
        # A flipped single row may be contiguous but still have a negative stride.
        target = torch.from_numpy(mask.copy(order="C")).long()
        return pixels.div_(255.0), target


class EpochSampler(RandomSampler):
    """Pass the epoch seed with indices, including to already running workers."""

    def set_epoch(self, seed):
        self.seed = seed % (2**32)
        data = self.data_source
        if isinstance(data, _B10Dataset):
            requested = (self.seed - data.sampling_seed) % (2**32) + 1
            if requested > data.epochs:
                raise ValueError("B epoch outside the run")
            if not hasattr(self, "_plans") or requested < self._planned_epoch:
                self._plans = sampling.b_plans(data, data.sampling_seed, data.epochs)
                self._planned_epoch = 0
            while self._planned_epoch < requested:
                self._order, self.audit = next(self._plans)
                self._planned_epoch += 1
            return
        self._order = None
        if getattr(data, "sampling_seed", None) is not None:
            phase = (self.seed - data.sampling_seed) % 2
            cycle = (self.seed - phase) % (2**32)
            if getattr(self, "_cycle", None) != cycle:
                self._halves = sampling.balanced_halves(data.groups, data.tile_counts, data.priority, cycle)
                self._halves = sampling.class_aware_halves(
                    self._halves, data.groups, data.focus_counts, data.focus,
                    data.class_aware_fraction, data.sampling_seed, cycle, data.priority,
                )
                self._cycle = cycle
            chosen = self._halves[phase] or self._halves[1 - phase]  # Single-tile dataset
            self._order = sampling.mixed_order(data, chosen, self.seed)

    def __len__(self):
        if getattr(self, "_order", None) is not None:
            return len(self._order)
        return super().__len__()

    def __iter__(self):
        # Match the previous fresh iterator: DataLoader draws a base seed,
        # then RandomSampler draws its permutation seed.
        rng = torch.Generator().manual_seed(self.seed)
        base = torch.empty((), dtype=torch.int64).random_(generator=rng).item()
        shuffle = torch.empty((), dtype=torch.int64).random_(generator=rng).item()
        self.generator = torch.Generator().manual_seed(shuffle)
        if isinstance(self.data_source, _GlobalDataset) and self.data_source.native:
            indices = self.data_source.shuffled_patches(self.generator, self._order)
        else:
            indices = super().__iter__()
        for index in indices:
            yield index, base, self.seed


def build_dataloaders(samples: Samples, batch_size: int = 2, num_workers: int = 0,
                      augment: bool = True, native_patches: bool = False):
    train = SegmentationDataset(samples["train"], augment=augment, native_patches=native_patches)
    validation = SegmentationDataset(samples["validation"])
    return _loaders(train, validation, batch_size, num_workers)


def _loaders(train, validation, batch_size, num_workers):
    sampler = EpochSampler(train)
    seed = getattr(train, "sampling_seed", None)
    sampler.set_epoch(torch.initial_seed() if seed is None else seed)
    options = dict(batch_size=batch_size, num_workers=num_workers, persistent_workers=num_workers > 0,
                   pin_memory=True)
    train_loader = DataLoader(train, sampler=sampler, generator=torch.Generator(), **options)
    if isinstance(validation, _B10Dataset) and num_workers:
        # Sequential scoring needs only one decoder for a contiguous run of tiles.
        options["num_workers"] = 1
    val_loader = DataLoader(validation, shuffle=False, generator=torch.Generator(), **options)
    return train_loader, val_loader


def training_weights(train_samples, num_classes, cap):
    """Logarithmic class weights from the labelled training pixels before augmentation."""
    counts = np.zeros(num_classes, dtype=np.int64)
    for _, path in train_samples:
        mask = np.load(path, allow_pickle=False)
        if (mask.ndim != 2 or not mask.size or mask.dtype.kind not in "iu"
                or mask.min() < 0 or mask.max() > IGNORE_INDEX):
            raise ValueError(f"Invalid class mask: {path}")
        histogram = np.bincount(mask.ravel(), minlength=num_classes)
        if histogram[num_classes:IGNORE_INDEX].any():
            raise ValueError(f"Invalid class mask: {path}")
        counts += histogram[:num_classes]
    return torch.from_numpy(weights_from_counts(counts, cap))


def _global_mask(path, ignored=()):
    """Read preconverted IDs only. An original RGB or indexed palette mask is invalid here."""
    with Image.open(path) as im:
        if im.format != "PNG" or im.mode != "L":
            raise ValueError(f"Expected a single-channel uint8 global ID PNG: {path}")
        ids = np.array(im)
    if ignored:
        lut = np.arange(256, dtype=np.uint8)
        lut[list(ignored)] = IGNORE_INDEX
        ids = cv2.LUT(ids, lut)
    return ids


def _histogram(tile):
    """OpenCV uses float32 bins. Count larger tiles with integer arithmetic."""
    if tile.size > 2**24:
        return np.bincount(tile.ravel(), minlength=256)
    return cv2.calcHist([tile], [0], None, [256], [0, 256]).ravel().astype(np.int64)


@lru_cache(maxsize=1)
def _source_encoder(root):
    # Build the 16 MiB RGB lookup table once per worker, outside the pickled dataset.
    return MaskEncoder(global_labels(root).color_to_id)


def _d16_mask(root, path, row):
    """Keep source IDs distinct. The global pool merges some labels D16 still needs."""
    payload = (root / "datasets" / row["mask"]).read_bytes()
    if hashlib.sha256(payload).hexdigest() != row["mask_sha256"]:
        raise ValueError(f"Source mask changed: {row['mask']}")
    source = row["source"]
    if source == "DroneImageDataset":
        bgr = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_UNCHANGED)
        if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError(f"Invalid RGB mask: {row['mask']}")
        return _source_encoder(root).encode(bgr[:, :, ::-1]).astype(np.uint8)

    # Preserve palette indices for MESSI. Codes 32..47 and 64..71 keep the source.
    mode, limit, person, prefix = ("P", 16, 5, "M") if source == "MESSI" else ("L", 8, 6, "U")
    with Image.open(io.BytesIO(payload)) as im:
        if im.mode != mode or im.format != "PNG":
            raise ValueError(f"Invalid {source} mask: {row['mask']}")
        raw = np.array(im)
    if np.any((raw >= limit) & (raw != IGNORE_INDEX)):
        raise ValueError(f"Unknown {source} ID: {row['mask']}")
    if row["split"] == "train" and row.get("pilot_key"):
        reviewed = _global_mask(path)
        raw[(raw == person) & (reviewed == IGNORE_INDEX)] = IGNORE_INDEX
    lut = np.arange(256, dtype=np.uint8)
    lut[:limit] += NATIVE_OFFSETS[prefix]
    return cv2.LUT(raw, lut)


def _sampling_maps(root, num_classes):
    """Balance halves in the 23-class pool. Only exact D16 labels earn extra slots."""
    from .label_pool import _schema

    labels, _, maps, _, _ = _schema(root)
    if labels.num_classes != num_classes:
        raise ValueError("D16 sampling requires the full global label pool")
    global_ids = np.full(256, IGNORE_INDEX, dtype=np.uint8)
    exact_ids = global_ids.copy()
    for name, table in maps.items():
        for native in np.flatnonzero(table < 254):
            label = f"{name[0]}{native:02d}"
            global_ids[code(label)] = table[native]
            if len(SOURCE_MAP.get(label, [])) == 1:
                exact_ids[code(label)] = table[native]
    return global_ids, exact_ids


def _pool_counts(histogram, lookup, num_classes):
    """Accumulate source-code counts into global bins, dropping ignore bin 255."""
    if lookup is None:
        return histogram[:num_classes].copy()
    totals = np.bincount(lookup, weights=histogram, minlength=256)
    return totals[:num_classes].astype(np.int64)


class _GlobalDataset(SegmentationDataset):
    """Index usable tiles once. Mixed batches cache one frame per batch slot."""

    def __init__(self, pairs, split, config, num_classes, ignored=(), *, scenes=None, priority=(),
                 focus=(), d16_root=None, source_rows=None):
        self.native = config["input_mode"] == "patch"
        self.ignored = ignored
        self.height, self.width = config["patch_size" if self.native else "image_size"]
        self.batch_size = config["batch_size"]
        self.workers = max(1, config["num_workers"])
        self.d16_root = d16_root
        self.source_rows = source_rows
        self.frame_shapes = {}
        self.counts = np.zeros(256 if d16_root else num_classes, dtype=np.int64)
        self.groups = []
        sampling = split == "train" and self.native and config.get("patch_sampling", False)
        self.sampling_seed = config["seed"] if sampling else None
        self.scenes = scenes or {}
        self.priority = priority
        self.focus = tuple(focus)
        self.class_aware_fraction = config.get("class_aware_fraction", 0.0) if sampling else 0.0
        if self.class_aware_fraction and not self.focus:
            raise ValueError("Class-aware sampling needs at least one target class")
        self._frames = OrderedDict()
        self._capacity = self.batch_size if sampling else 1
        tile_counts = []
        focus_counts = []
        global_ids = exact_ids = None
        if d16_root and split == "train":
            global_ids, exact_ids = _sampling_maps(d16_root, num_classes)
        samples = []
        for image, mask in pairs:
            ids = self._read_mask(mask)
            with Image.open(image) as rgb:
                if rgb.size != ids.shape[::-1]:
                    raise ValueError(f"Image/mask size mismatch: {image}, {mask}")
            if not d16_root and np.any((ids >= num_classes) & (ids != IGNORE_INDEX)):
                raise ValueError(f"Unknown global class ID: {mask}")
            if self.native:
                ys, xs = offsets(ids.shape[0], self.height), offsets(ids.shape[1], self.width)
            else:
                ids = cv2.resize(ids, (self.width, self.height), interpolation=cv2.INTER_NEAREST)
                ys = xs = [0]
            self.frame_shapes[image] = ids.shape
            start = len(samples)
            for y in ys:
                for x in xs:
                    tile = ids[y:y+self.height, x:x+self.width]
                    if split == "train":
                        hist = _histogram(tile)
                        counts = _pool_counts(hist, global_ids, num_classes)
                        if not counts.any():
                            continue
                        self.counts += hist if d16_root else counts
                        if sampling:
                            tile_counts.append(counts)
                        if sampling and d16_root:
                            focus_counts.append(_pool_counts(hist, exact_ids, num_classes))
                    elif not d16_root and np.all(tile == IGNORE_INDEX):
                        continue
                    # D16 validation includes void tiles for full-frame stitching.
                    samples.append((image, mask, y, x))
            if len(samples) > start:
                self.groups.append((start, len(samples) - start))
        if not samples:
            raise ValueError(f"No usable global samples for {split}")
        self.tile_counts = np.stack(tile_counts) if sampling else None
        self.focus_counts = np.stack(focus_counts) if focus_counts else self.tile_counts
        super().__init__(samples, augment=split == "train" and config["augmentation"],
                         native_patches=self.native)

    def _read_mask(self, path):
        if self.d16_root:
            return _d16_mask(self.d16_root, path, self.source_rows[path])
        return _global_mask(path, self.ignored)

    def tile_info(self, index):
        image, _, y, x = self._samples[index]
        return image, y, x, *self.frame_shapes[image]

    def shuffled_patches(self, generator, order=None):
        if order is None:
            order = []
            for group in torch.randperm(len(self.groups), generator=generator).tolist():
                start, length = self.groups[group]
                order.extend((torch.randperm(length, generator=generator) + start).tolist())
        # Dispatch contiguous runs of complete batches to each worker.
        batches = len(order) // self.batch_size
        n, extra = divmod(batches, self.workers)
        for i in range(batches):
            offset, worker = divmod(i, self.workers)
            start = (worker * n + min(worker, extra) + offset) * self.batch_size
            yield from order[start:start+self.batch_size]
        yield from order[batches*self.batch_size:]

    def _read_pair(self, image, mask):
        rgb = cv2.imread(str(image), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        return rgb, self._read_mask(mask)

    def _load(self, index):
        image, mask, y, x = self._samples[index]
        key = image, mask
        if key not in self._frames:
            if len(self._frames) >= self._capacity:
                self._frames.popitem(last=False)
            rgb, ids = self._read_pair(image, mask)
            if rgb is None or rgb.shape[:2] != ids.shape:
                raise ValueError(f"Unreadable or mismatched global pair: {image}, {mask}")
            if not self.native:
                rgb = cv2.resize(rgb, (self.width, self.height), interpolation=cv2.INTER_AREA)
                ids = cv2.resize(ids, (self.width, self.height), interpolation=cv2.INTER_NEAREST)
            self._frames[key] = rgb[:, :, ::-1], ids
        self._frames.move_to_end(key)
        rgb, ids = self._frames[key]
        roi = np.s_[y:y+self.height, x:x+self.width]
        return rgb[roi], ids[roi]


def _source_rows(root, samples):
    """Match global paths to original source masks, checking the split before opening files."""
    from .label_pool import OUTPUT, _catalog

    rows = {}
    for row in _catalog(root):
        if row["split"] in ("train", "validation"):
            rows[root / OUTPUT / row["mask"]] = row
    for split in ("train", "validation"):
        for image, mask in samples[split]:
            row = rows.get(mask)
            if not row or row["split"] != split or image != root / "datasets" / row["photo"]:
                raise ValueError(f"Invalid D16 pair for {split}: {image}, {mask}")
    return rows


def build_global_dataloaders(samples: Samples, config: dict, num_classes: int, ignored=(),
                             *, scenes=None, priority=(), focus=(), d16_root=None):
    """Return train and validation loaders, plus global weights or D16 source counts."""
    rows = None
    if config.get("taxonomy") == "d16":
        if not d16_root or ignored or config["input_mode"] != "patch":
            raise ValueError("D16 requires the project root, native patches and its own ignore rules")
        rows = _source_rows(d16_root, samples)
    else:
        d16_root = None
    train = _GlobalDataset(samples["train"], "train", config, num_classes, ignored,
                           scenes=scenes, priority=priority, focus=focus, d16_root=d16_root, source_rows=rows)
    validation = _GlobalDataset(samples["validation"], "validation", config, num_classes, ignored,
                                d16_root=d16_root, source_rows=rows)
    statistics = train.counts
    if not d16_root:
        statistics = torch.from_numpy(weights_from_counts(train.counts, config["class_weight_cap"]))
    loaders = _loaders(train, validation, config["batch_size"], config["num_workers"])
    return *loaders, statistics


def batch_mass(masks, weights):
    """Denominator of weighted mean cross entropy, excluding ignored pixels."""
    if weights is None:
        return (masks != IGNORE_INDEX).sum().item()
    counts = torch.bincount(masks.reshape(-1), minlength=len(weights))
    return (counts[:len(weights)] * weights).sum().item()


class _B10Dataset(_GlobalDataset):
    """Reuse the native tile reader, augmentation and scene-mixed batch order."""

    def __init__(self, root, config, rows, split, manifest_hash):
        from .d10 import DATA, LOOKUP, INDEX_SHA, data_path
        self.mix = data_path(config) != DATA
        self.root = root
        self.rows = [r for r in rows if r["split"] == split]
        self.native = True
        self.d16_root = None
        self.ignored = ()
        self.size = self.height, self.width = tuple(config["patch_size"])
        self.batch_size = config["batch_size"]
        self.workers = max(1, config["num_workers"])
        training = split == "train"
        self.sampling_seed = config["seed"] if training else None
        self.epochs = config["epochs"]
        self._frames = OrderedDict()
        self._capacity = self.batch_size if training else 1
        self.frame_shapes = {}
        samples, coordinates = [], []
        self.digests = {}
        for j, row in enumerate(self.rows):
            image, mask = (root / "datasets" / row[key] for key in ("photo", "mask"))
            if not image.is_file() or not mask.is_file():
                raise FileNotFoundError(row["id"])
            self.digests[image], self.digests[mask] = row["photo_sha256"], row["sha256"]
            h, w = int(row["height"]), int(row["width"])
            self.frame_shapes[image] = (h, w)
            for y in offsets(h, self.height):
                for x in offsets(w, self.width):
                    coordinates.append((j, y, x))
                    samples.append((image, mask, y, x))
        self.xy = np.asarray(coordinates, dtype=np.int32)
        if not samples:
            raise ValueError("Empty B split")
        if training and self.mix:
            from .d10_mix import indexed_samples
            samples = indexed_samples(self, root / data_path(config), manifest_hash)
            self.scene_ids = sampling.sampling_scenes(root, self.rows)
            self.scenes = {root / "datasets" / r["photo"]: self.scene_ids[j]
                           for j, r in enumerate(self.rows)}
        elif training:
            # Compact native histograms are for sampling only, never targets.
            payload = (root / DATA / "patch_index.npz").read_bytes()
            if hashlib.sha256(payload).hexdigest() != INDEX_SHA:
                raise ValueError("Training patch index changed")
            with np.load(io.BytesIO(payload), allow_pickle=False) as index:
                if str(index["manifest"]) != manifest_hash or not np.array_equal(self.xy, index["xy"]):
                    raise ValueError("B patch coordinates or manifest changed")
                self.h, self.hard = index["tiles"], index["hard"]
            source_offsets = {name: NATIVE_OFFSETS[name[0]] for name in SOURCES}
            base = np.array([source_offsets[row["source"]] for row in self.rows])[self.xy[:, 0]]
            self.counts = np.zeros((len(self.xy), 10), np.int64)
            for k in range(24):
                mapped = LOOKUP[base + k]
                take = mapped != 255
                self.counts[take, mapped[take]] += self.h[take, k]
            if not self.counts.sum(0).all():
                raise ValueError("Missing B class in training tiles")
        SegmentationDataset.__init__(self, samples, augment=training and config["augmentation"],
                                     native_patches=True)

    def read_frame(self, index):
        """Read a verified full B frame (BGR and final labels), without augmentation."""
        row = self.rows[index]
        return self._read_pair(self.root / "datasets" / row["photo"],
                               self.root / "datasets" / row["mask"])

    def _read_pair(self, image, mask):
        def read(path, flags):
            payload = path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != self.digests[path]:
                raise ValueError(f"File changed after validation: {path}")
            return cv2.imdecode(np.frombuffer(payload, np.uint8), flags)
        bgr = read(image, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        labels = read(mask, cv2.IMREAD_UNCHANGED)
        if labels is None or labels.shape != self.frame_shapes[image] or labels.dtype != np.uint8:
            raise ValueError(f"Invalid B target: {mask}")
        return bgr, labels


def b_dataset(root, config, split):
    """Join original photos and final B masks using the validated project catalog."""
    from .d10 import DATA, GROUPS, LOOKUP, NAMES, data_path
    from .label_pool import _catalog

    folder = root / data_path(config)
    if folder != root / DATA:
        from .d10_mix import VALIDATION_SHA, catalog
        info, rows = catalog(folder, NAMES, GROUPS)
        ds = _B10Dataset(root, config, rows, split, info["manifest_sha256"])
        if len(ds.rows) != info["splits"][split]["frames"]:
            raise ValueError("B split count changed")
        return ds, VALIDATION_SHA
    info = json.loads((folder / "validation.json").read_bytes())
    payload = (folder / "manifest.csv").read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if (info["status"] != "passed" or info["dataset"] != DATA.name or info["manifest_sha256"] != digest
            or info["lookup"] != LOOKUP.tolist() or info["names"] != NAMES
            or info["groups"] != [list(g) for g in GROUPS]):
        raise ValueError("Incompatible B manifest")
    rows = list(csv.DictReader(io.StringIO(payload.decode("utf-8-sig"))))
    for row, raw in zip(rows, _catalog(root), strict=True):
        if (any(row[k] != raw[k] for k in ("source", "id", "split", "group", "photo", "width", "height", "photo_sha256"))
                or row["native_sha256"] != raw["mask_sha256"] or row["mask"] != DATA.name + "/" + raw["mask"]):
            raise ValueError("B data does not match datasets/pairs.csv")
    ds = _B10Dataset(root, config, rows, split, digest)
    if len(ds.rows) != info["splits"][split]["frames"]:
        raise ValueError("B split count changed")
    return ds, digest


def b_loaders(root, config):
    train, digest = b_dataset(root, config, "train")
    validation, other = b_dataset(root, config, "validation")
    if digest != other:
        raise ValueError("Dataset changed during setup")
    counts = train.weight_counts if train.mix else train.counts.sum(0)
    weights = torch.from_numpy(weights_from_counts(counts, config["class_weight_cap"]))
    loaders = _loaders(train, validation, config["batch_size"], config["num_workers"])
    return *loaders, weights, digest
