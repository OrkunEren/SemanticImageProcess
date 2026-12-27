"""Cache image pairs and feed batches to PyTorch. No downloads or training on import."""
import csv
from collections import OrderedDict
import hashlib
import json
import logging
from pathlib import Path
import random
import shutil

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, RandomSampler, get_worker_info

from .data_io import IGNORE_INDEX, MaskEncoder, is_external, load_pair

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


def offsets(length, size):
    """Shift the last tile inward so no pixels at the image edge are dropped."""
    if not 0 < size <= length:
        raise ValueError(f"Patch dimension {size} is invalid for axis of length {length}")
    starts = list(range(0, length - size + 1, size))
    if starts[-1] != length - size:
        starts.append(length - size)
    return starts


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
        return pixels.div_(255.0), torch.from_numpy(np.ascontiguousarray(mask)).long()


def _balanced_halves(groups, counts, priority, seed):
    """Partition each image once per two epochs, without replacement."""
    rng = random.Random(seed)
    frequency = (counts > 0).sum(axis=0)
    rank = np.argsort(frequency)
    scale = np.sqrt(np.maximum(frequency, 1))
    priority = list(priority)
    delta = np.zeros(len(frequency))
    halves = ([], [])

    def key(index):
        hist = counts[index]
        rare = next(c for c in rank if hist[c])
        return tuple(hist[priority] > 0), rare, tuple(hist[priority]), hist[rare]

    for start, size in groups:
        indices = list(range(start, start + size))
        rng.shuffle(indices)
        indices.sort(key=key)
        # Adjacent tiles with similar content go to opposite halves. Choose the
        # orientation that best balances class presence across the whole pool.
        options = []
        for parity in (0, 1):
            a, b = indices[parity::2], indices[1-parity::2]
            diff = delta + (counts[a] > 0).sum(0) - (counts[b] > 0).sum(0)
            cost = 5 * np.abs(diff[priority]).sum() + (np.abs(diff) / scale).sum()
            gap = abs(len(halves[0]) + len(a) - len(halves[1]) - len(b))
            options.append((gap, cost, rng.random(), a, b, diff))
        _, _, _, first, second, delta = min(options)
        halves[0].extend(first)
        halves[1].extend(second)
    return halves


class EpochSampler(RandomSampler):
    """Pass the epoch seed with indices, including to already running workers."""

    def set_epoch(self, seed):
        self.seed = seed % (2**32)
        self._order = None
        data = self.data_source
        if getattr(data, "sampling_seed", None) is not None:
            phase = (self.seed - data.sampling_seed) % 2
            cycle = (self.seed - phase) % (2**32)
            if getattr(self, "_cycle", None) != cycle:
                self._halves = _balanced_halves(data.groups, data.tile_counts, data.priority, cycle)
                self._cycle = cycle
            chosen = self._halves[phase] or self._halves[1 - phase]  # Single-tile dataset
            self._order = data.mixed_order(chosen, self.seed)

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
    return _weights_from_counts(counts, cap)


def _weights_from_counts(counts, cap):
    if not counts.any():
        raise ValueError("No training pixels")

    weights = np.ones(len(counts), dtype=np.float32)
    present = counts > 0
    weights[present] = np.minimum(cap, 1 + np.log10(counts.max() / counts[present]))
    return torch.from_numpy(weights)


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


class _GlobalDataset(SegmentationDataset):
    """Index usable tiles once. Mixed batches cache one frame per batch slot."""

    def __init__(self, pairs, split, config, num_classes, ignored=(), *, scenes=None, priority=()):
        self.native = config["input_mode"] == "patch"
        self.ignored = ignored
        self.height, self.width = config["patch_size" if self.native else "image_size"]
        self.batch_size = config["batch_size"]
        self.workers = max(1, config["num_workers"])
        self.counts = np.zeros(num_classes, dtype=np.int64)
        self.groups = []
        sampling = split == "train" and self.native and config.get("patch_sampling", False)
        self.sampling_seed = config["seed"] if sampling else None
        self.scenes = scenes or {}
        self.priority = priority
        self._frames = OrderedDict()
        self._capacity = self.batch_size if sampling else 1
        tile_counts = []
        samples = []
        for image, mask in pairs:
            ids = _global_mask(mask, self.ignored)
            with Image.open(image) as rgb:
                if rgb.size != ids.shape[::-1]:
                    raise ValueError(f"Image/mask size mismatch: {image}, {mask}")
            if np.any((ids >= num_classes) & (ids != IGNORE_INDEX)):
                raise ValueError(f"Unknown global class ID: {mask}")
            if self.native:
                ys, xs = offsets(ids.shape[0], self.height), offsets(ids.shape[1], self.width)
            else:
                ids = cv2.resize(ids, (self.width, self.height), interpolation=cv2.INTER_NEAREST)
                ys = xs = [0]
            start = len(samples)
            for y in ys:
                for x in xs:
                    tile = ids[y:y+self.height, x:x+self.width]
                    if np.all(tile == IGNORE_INDEX):
                        continue
                    samples.append((image, mask, y, x))
                    if split == "train":
                        if tile.size <= 2**24:
                            hist = cv2.calcHist([tile], [0], None, [256], [0, 256])
                            counts = hist.ravel()[:num_classes].astype(np.int64)
                        else:
                            counts = np.bincount(tile.ravel(), minlength=num_classes)[:num_classes]
                        self.counts += counts
                        if sampling:
                            tile_counts.append(counts)
            if len(samples) > start:
                self.groups.append((start, len(samples) - start))
        if not samples:
            raise ValueError(f"No usable global samples for {split}")
        self.tile_counts = np.stack(tile_counts) if sampling else None
        super().__init__(samples, augment=split == "train" and config["augmentation"],
                         native_patches=self.native)

    def mixed_order(self, selected, seed):
        """Spread a stream of adjacent scene blocks across the columns of each batch."""
        rng = random.Random(seed)
        by_scene = {}
        for idx in selected:
            image = self._samples[idx][0]
            scene = self.scenes.get(image, image)
            by_scene.setdefault(scene, {}).setdefault(image, []).append(idx)
        scenes = list(by_scene.values())
        rng.shuffle(scenes)
        stream = []
        for scene in scenes:
            frames = list(scene.values())
            rng.shuffle(frames)
            for frame in frames:
                rng.shuffle(frame)
                stream.extend(frame)
        # Two slots in a batch are at least floor(N / B) apart in the stream.
        # A scene no larger than that cannot occur twice in the same batch.
        rows, extra = divmod(len(stream), self.batch_size)
        order = [0] * len(stream)
        start = 0
        for column in range(min(self.batch_size, len(stream))):
            end = start + rows + (column < extra)
            order[column::self.batch_size] = stream[start:end]
            start = end
        return order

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

    def _load(self, index):
        image, mask, y, x = self._samples[index]
        key = image, mask
        if key not in self._frames:
            if len(self._frames) >= self._capacity:
                self._frames.popitem(last=False)
            rgb = cv2.imread(str(image), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            ids = _global_mask(mask, self.ignored)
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


def build_global_dataloaders(samples: Samples, config: dict, num_classes: int, ignored=(),
                             *, scenes=None, priority=()):
    """Use the unified training/validation manifests without creating a disk patch cache."""
    train = _GlobalDataset(samples["train"], "train", config, num_classes, ignored,
                           scenes=scenes, priority=priority)
    validation = _GlobalDataset(samples["validation"], "validation", config, num_classes, ignored)
    weights = _weights_from_counts(train.counts, config["class_weight_cap"])
    loaders = _loaders(train, validation, config["batch_size"], config["num_workers"])
    return *loaders, weights


def batch_mass(masks, weights):
    """Denominator of weighted mean cross entropy, excluding ignored pixels."""
    if weights is None:
        return (masks != IGNORE_INDEX).sum().item()
    counts = torch.bincount(masks.reshape(-1), minlength=len(weights))
    return (counts[:len(weights)] * weights).sum().item()
