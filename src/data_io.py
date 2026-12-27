"""Image pairs, palettes, scene grouping and frozen dataset manifests."""
import csv
import hashlib
import json
import logging
import random
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger("segmentation.data")
RGB = tuple[int, int, int]
LINKS = Path(__file__).with_name("scene_links.csv")
IGNORE_COLOR = (255, 0, 255)
IGNORE_INDEX = 255
GLOBAL_CSV = Path("class_dict.csv")
CLASS_CSV = Path("Dataset/training_set/gt/semantic/class_dict.csv")


def is_external(path: Path) -> bool:
    return path.stem.startswith("hf_") and path.parent.parent.parent.name == "external_data"


@dataclass(frozen=True, slots=True)
class Label:
    class_id: int
    name: str
    color: RGB


class LabelManager:
    """Explicit IDs define model channels. Older snapshots used CSV row order."""

    def __init__(self, csv_path: Path, *, require_ids=False):
        labels = []
        colors, names, ids = set(), set(), set()
        with csv_path.open(encoding="utf-8-sig", newline="") as f:
            rows = csv.DictReader(f, skipinitialspace=True)
            if not {"name", "r", "g", "b"}.issubset(rows.fieldnames or []):
                raise ValueError("Invalid CSV columns")
            if require_ids and "id" not in rows.fieldnames:
                raise ValueError("Global class_dict.csv requires an explicit id column")
            for i, row in enumerate(rows):
                try:
                    class_id = int(row["id"]) if "id" in row else i
                except (TypeError, ValueError) as error:
                    raise ValueError(f"Invalid class ID at row {rows.line_num}") from error
                if not 0 <= class_id <= 127 or class_id in ids:
                    raise ValueError(f"Invalid or duplicate class ID {class_id}")
                name = (row["name"] or "").strip()
                if not name or name in names:
                    raise ValueError(f"Empty or duplicate label name at row {rows.line_num}")
                try:
                    color = tuple(int(row[c]) for c in "rgb")
                except (ValueError, TypeError) as error:
                    raise ValueError(f"Invalid RGB value at row {rows.line_num}") from error
                if color in colors or not all(0 <= c <= 255 for c in color):
                    raise ValueError(f"Invalid or duplicate color: {color}")
                if require_ids and color == IGNORE_COLOR:
                    raise ValueError(f"RGB {color} is reserved for ignored pixels")
                ids.add(class_id)
                names.add(name)
                colors.add(color)
                labels.append(Label(class_id, name, color))
        if not labels:
            raise ValueError("No labels found")
        if ids != set(range(len(labels))):
            raise ValueError("Class IDs must be contiguous starting at 0")
        self.labels = tuple(sorted(labels, key=lambda label: label.class_id))

    @property
    def num_classes(self):
        return len(self.labels)

    @property
    def color_to_id(self):
        return {label.color: label.class_id for label in self.labels}

    @property
    def name_to_id(self):
        return {label.name: label.class_id for label in self.labels}

    def check_snapshot(self, directory: Path) -> None:
        """Reject incompatible resume and fine-tuning attempts before loading weights."""
        if LabelManager(directory / GLOBAL_CSV).labels != self.labels:
            raise ValueError(f"Checkpoint class names, order or colors differ in {directory / GLOBAL_CSV}")


def global_labels(project_root: Path) -> LabelManager:
    """Load the single project vocabulary for all data sources and model outputs."""
    return LabelManager(project_root / GLOBAL_CSV, require_ids=True)


def _pack(rgb):
    r, g, b = rgb
    return (r << 16) | (g << 8) | b


class MaskEncoder:
    """Keep original signed cache IDs. External masks may also contain ignore pixels."""

    def __init__(self, color_to_id: dict[RGB, int]):
        if not color_to_id:
            raise ValueError("color_to_id cannot be empty")
        self._lut = np.full(2**24, -1, dtype=np.int8)
        self._valid_ids = np.zeros(256, dtype=bool)
        self._valid_ids[IGNORE_INDEX] = True
        for color, class_id in color_to_id.items():
            if not 0 <= class_id <= 127:
                raise ValueError("class_id must be in [0, 127]")
            self._lut[_pack(color)] = class_id
            self._valid_ids[class_id] = True

    def encode(self, mask, *, allow_ignore=False):
        if allow_ignore and mask is not None and mask.ndim == 2:
            if mask.dtype != np.uint8 or not mask.size:
                raise ValueError("Expected a nonempty uint8 global ID mask")
            if not self._valid_ids[mask].all():
                raise ValueError("Unknown global class ID in mask")
            return mask.copy()
        if (mask is None or mask.dtype != np.uint8 or mask.ndim != 3 or
                mask.shape[-1] != 3 or not mask.size):
            raise ValueError("Expected a nonempty RGB uint8 mask")
        packed = _pack(mask[..., i].astype(np.uint32) for i in range(3))
        result = self._lut[packed]
        unknown = result == -1
        if allow_ignore:
            if self._lut[_pack(IGNORE_COLOR)] != -1:
                raise ValueError("External ignore color collides with project palette")
            unknown &= packed != _pack(IGNORE_COLOR)
        invalid = np.count_nonzero(unknown)
        if invalid:
            raise ValueError(f"{invalid} invalid pixels found")
        return result.astype(np.uint8) if allow_ignore else result


class DatasetFileManager:
    """Match the original local collection by unique image stems."""

    def __init__(self, image_dir: Path, mask_dir: Path):
        self._image_dir, self._mask_dir = image_dir, mask_dir
        for path in (image_dir, mask_dir):
            if not path.is_dir():
                raise NotADirectoryError(path)

    @staticmethod
    def _index_files(directory, extensions):
        paths = {}
        for path in directory.rglob("*"):
            if path.suffix.lower() in extensions and path.is_file():
                if path.stem in paths:
                    raise ValueError(f"Duplicate file: {path}")
                paths[path.stem] = path
        return paths

    def collect_files(self):
        images = self._index_files(self._image_dir, {".jpg", ".jpeg"})
        masks = self._index_files(self._mask_dir, {".png"})
        if not images or not masks:
            raise ValueError("Dataset is empty")
        if images.keys() != masks.keys():
            raise ValueError(f"Missing masks: {images.keys() - masks.keys()}\n"
                             f"Missing images: {masks.keys() - images.keys()}")
        return {images[key]: masks[key] for key in sorted(images)}


def read_image(image_path: Path):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def read_mask(mask_path: Path):
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if mask is not None and mask.ndim == 2 and mask.dtype == np.uint8 and is_external(mask_path):
        return mask
    if mask is None or mask.ndim != 3 or mask.shape[-1] != 3 or mask.dtype != np.uint8:
        raise ValueError(f"Expected an RGB uint8 mask: {mask_path}")
    return cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)


def load_pair(image_path: Path, mask_path: Path):
    image, mask = read_image(image_path), read_mask(mask_path)
    if image.shape[:2] != mask.shape[:2]:
        raise ValueError(f"Image and mask dimensions do not match: {image_path}, {mask_path}")
    return image, mask


def save_manifest(paired_files, dataset_root, output_path, split_by_image):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "source_id", "image_path", "mask_path", "split"])
        for i, (image, mask) in enumerate(paired_files.items()):
            writer.writerow([i, image.stem, image.relative_to(dataset_root).as_posix(),
                             mask.relative_to(dataset_root).as_posix(), split_by_image[image]])


def load_manifest(manifest_path, dataset_root):
    samples = {"train": [], "validation": [], "test": []}
    with manifest_path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            samples[row["split"]].append((dataset_root / row["image_path"],
                                          dataset_root / row["mask_path"]))
    return samples


def save_classes(labels, output_path):
    data = {"schema_version": 1, "classes": [asdict(label) for label in labels]}
    encoded = json.dumps(data, indent=4, ensure_ascii=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.is_file():
        if json.loads(output_path.read_text(encoding="utf-8")) != json.loads(encoded):
            raise ValueError("Saved class definitions do not match CSV")
        return
    output_path.write_text(encoded, encoding="utf-8")


def save_dataset_statistics(labels, total_counts, image_counts, total_images,
                            dataset_fingerprint, output_path):
    data = {
        "schema_version": 2, "dataset_fingerprint": dataset_fingerprint,
        "total_images": total_images, "total_pixels": int(total_counts.sum()),
        "num_classes": len(labels),
        "classes": [{"class_id": label.class_id, "name": label.name,
                     "pixel_count": int(total_counts[label.class_id]),
                     "image_count": int(image_counts[label.class_id])} for label in labels],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=4), encoding="utf-8")


def load_dataset_statistics(input_path, dataset_fingerprint):
    if input_path.is_file():
        data = json.loads(input_path.read_text(encoding="utf-8"))
        if data.get("schema_version") == 2 and data.get("dataset_fingerprint") == dataset_fingerprint:
            return data
    return None


def reconstruct_statistics(data):
    total, images = np.zeros((2, data["num_classes"]), dtype=np.int64)
    for item in data["classes"]:
        i = item["class_id"]
        total[i], images[i] = item["pixel_count"], item["image_count"]
    return total, images


def capture_time(path):
    with Image.open(path) as image:
        value = image.getexif().get_ifd(34665).get(36867)
    if not value:
        raise ValueError(f"Missing EXIF DateTimeOriginal: {path}")
    return datetime.strptime(value, "%Y:%m:%d %H:%M:%S")


def scene_groups(paths):
    # Five minutes of inactivity separates capture sessions.
    times = sorted((capture_time(path), path) for path in paths)
    sessions = {}
    previous = None
    for time, path in times:
        if previous is None or (time - previous).total_seconds() > 300:
            session = path.stem
        sessions[path.stem] = session
        previous = time

    # Freeze the reviewed dataset membership. Rebuild links for new images.
    with LINKS.open(newline="") as file:
        links = list(csv.reader(file))
    if len(sessions) != len(times) or {i for row in links for i in row[:2]} != set(sessions):
        raise ValueError("Image IDs changed. Regenerate scene_links.csv before splitting.")
    for left, right, _ in links:
        a, b = sessions[left], sessions[right]
        if a != b:
            sessions = {i: a if group == b else group for i, group in sessions.items()}
    groups = {}
    for _, path in times:
        groups.setdefault(sessions[path.stem], []).append(path)
    return list(groups.values())


def split_dataset(paired_files: dict[Path, Path], seed: int = 42, *,
                  train_ratio: float = 0.7, validation_ratio: float = 0.2):
    groups = scene_groups(paired_files)
    if len(groups) < 3:
        raise ValueError("Need at least three independent scene groups")
    random.Random(seed).shuffle(groups)
    # Keep one assignment for each reachable (train, validation) size.
    states = {(0, 0): ()}
    for group in groups:
        updated = {}
        for (t, v), assignment in states.items():
            for index, sizes in enumerate(((t + len(group), v), (t, v + len(group)), (t, v))):
                updated.setdefault(sizes, assignment + (index,))
        states = updated

    n = len(paired_files)
    targets = (n * train_ratio, n * validation_ratio, n * (1 - train_ratio - validation_ratio))

    def cost(pair):
        t, v = pair
        return sum((x - y) ** 2 for x, y in zip((t, v, n - t - v), targets))

    sizes = min((k for k in states if min(k) and sum(k) < n), key=cost)
    result = ({}, {}, {})
    for group, index in zip(groups, states[sizes]):
        result[index].update((path, paired_files[path]) for path in group)
    return result


def check_manifest(samples):
    paths = [path for pairs in samples.values() for path, _ in pairs]
    split = {path: name for name, pairs in samples.items() for path, _ in pairs}
    if len(paths) != len(split) or any(not pairs for pairs in samples.values()):
        raise ValueError("Duplicate samples or empty split")
    for group in scene_groups(paths):
        if len({split[path] for path in group}) != 1:
            raise ValueError("Scene leakage in manifest. Run prepare_dataset.py again.")


# Hugging Face imports are explicit and immutable. Training never contacts the Hub.
def external_manifest_path(project_root: Path, config: dict) -> Path:
    sources = json.dumps(config["huggingface"]["sources"], sort_keys=True, allow_nan=False)
    key = hashlib.sha256(sources.encode("utf-8")).hexdigest()[:20]
    return project_root / "external_data" / key / "manifest.csv"


def _palette(labels):
    if IGNORE_COLOR in labels.color_to_id:
        raise ValueError(f"RGB {IGNORE_COLOR} is reserved for ignored external pixels")
    return {label.name: list(label.color) for label in labels.labels}


def _external_pairs(project_root, config, labels):
    manifest = external_manifest_path(project_root, config)
    folder = manifest.parent
    if not manifest.is_file():
        raise FileNotFoundError("Run python prepare_dataset.py --import-hf for this configuration")
    meta = json.loads((folder / "import.json").read_text(encoding="utf8"))
    sources = config["huggingface"]["sources"]
    if (meta["sources"] != sources or meta["palette"] != _palette(labels)
            or meta.get("global_ids", labels.name_to_id) != labels.name_to_id):
        raise ValueError("Imported palette or source settings changed")
    pairs = []
    with manifest.open(encoding="utf8", newline="") as f:
        rows = csv.DictReader(f)
        for index, src in enumerate(sources):
            for number in range(src["max_images"]):
                row = next(rows, None)
                name = f"hf_{folder.name}_{index}_{number:06}"
                if (not row or row["source_id"] != name or row["dataset"] != src["dataset"]
                        or row["split"] != "train"):
                    raise ValueError(f"Unexpected external manifest row for {name}")
                image = folder / "images" / f"{name}.png"
                mask = folder / "masks" / f"{name}.png"
                if not image.is_file() or not mask.is_file():
                    raise FileNotFoundError(f"Missing imported image or mask: {name}")
                pairs.append((image, mask))
        if next(rows, None) is not None:
            raise ValueError("Unexpected extra rows in external manifest")
    return pairs


def load_training_samples(project_root: Path, config: dict, label_manager):
    if config["training"].get("dataset_mode") == "global":
        from .label_pool import load_global
        labels, samples, _ = load_global(project_root)
        if labels.labels != label_manager.labels:
            raise ValueError("Use the generated datasets/global/class_dict.csv for global samples")
        return samples
    samples = load_manifest(project_root / "metadata/manifest.csv", project_root / "DroneImageDataset")
    check_manifest(samples)
    if config["huggingface"]["enabled"]:
        extra = _external_pairs(project_root, config, label_manager)
        samples["train"].extend(extra)
        logger.info("Added %d local Hugging Face samples to training", len(extra))
    return samples


def _source_mapping(source, labels):
    """IDs (including paletted images) or explicit R,G,B keys, never implicit class order."""
    mapping = {}
    rgb = None
    for key, target in source["class_map"].items():
        global_id = target if type(target) is int else labels.name_to_id.get(target)
        if global_id is None or not 0 <= global_id < labels.num_classes:
            raise ValueError(f"{source['dataset']}: unknown project class {target!r}")
        parts = str(key).split(",")
        color = len(parts) == 3
        if len(parts) not in {1, 3} or rgb is not None and color != rgb:
            raise ValueError("Use either mask IDs or 'R,G,B' keys throughout one class_map")
        rgb = color
        values = tuple(int(value) for value in parts)
        if any(v < 0 or v > (255 if rgb else 65535) for v in values):
            raise ValueError(f"Invalid source ID or color {key}")
        code = _pack(values) if rgb else values[0]
        if code in mapping:
            raise ValueError(f"Duplicate source code {key}")
        mapping[code] = global_id
    missing = set(source.get("target_images", {})) - {labels.labels[i].name for i in mapping.values()}
    if missing:
        raise ValueError(f"{source['dataset']}: target classes missing from class_map: {sorted(missing)}")
    return rgb, mapping


def _map_mask(mask, rgb, mapping):
    if rgb and isinstance(mask, Image.Image) and mask.mode == "P":
        mask = mask.convert("RGB")
    array = np.asarray(mask)
    if rgb:
        if array.ndim != 3 or array.shape[-1] != 3 or array.dtype != np.uint8:
            raise ValueError("Color class_map requires an RGB mask")
        codes = _pack(array[..., i].astype(np.uint32) for i in range(3))
        result = np.full(codes.shape, IGNORE_INDEX, dtype=np.uint8)
        for code, target in mapping.items():
            result[codes == code] = target
        return result
    if (array.ndim != 2 or array.dtype.kind not in "iub" or not array.size
            or array.min() < 0 or array.max() > 65535):
        raise ValueError("ID class_map requires a single-channel integer mask (0–65535)")
    lut = np.full(65536, IGNORE_INDEX, dtype=np.uint8)
    for code, target in mapping.items():
        lut[code] = target
    return lut[array.astype(np.uint16, copy=False)]


def _stream_source(source):
    # Heavy optional imports stay out of the training process and Windows data workers.
    from datasets import load_dataset

    return load_dataset(source["dataset"], name=source.get("subset"),
                        split=source["split"], revision=source.get("revision"), streaming=True)


def _eligible(row, source):
    # SegFly stores its training, validation and test scenes in the same Hub split.
    if source["dataset"].casefold() == "markus-42/segfly":
        if row["modality"] != "RGB" or row["scene"] not in {
            "scene_01", "scene_02", "scene_03", "scene_04", "scene_05"
        }:
            return False
    for key, choices in source["filters"].items():
        if key not in row:
            raise ValueError(f"{source['dataset']}: missing filter column {key!r}")
        if row[key] not in choices:
            return False
    return True


def segfly_candidates(source, stats):
    """Survey SegFly masks across train scenes. Call image() in _ref order to reuse one RGB group.

    The cap counts Parquet range reads, including footers, not Hub API calls or transport retries.
    Only groups with unambiguous scene, sensor and height statistics are eligible.
    """
    from collections import defaultdict
    from functools import lru_cache, partial
    from io import BytesIO, RawIOBase

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem

    if (source["dataset"].casefold() != "markus-42/segfly" or source["split"] != "train"
            or source.get("subset") not in (None, "default")
            or (source["image_column"], source["mask_column"]) != ("image", "label")):
        raise ValueError("SegFly Parquet selection requires the original train split, image and label")
    limit = source["parquet_budget_mib"] * 1024**2
    info = HfApi().dataset_info(source["dataset"], revision=source.get("revision"))
    paths = sorted(p.rfilename for p in info.siblings
                   if p.rfilename.startswith("data/train-") and p.rfilename.endswith(".parquet"))
    n = min(source["parquet_shards"], len(paths))
    if not n:
        raise ValueError("No SegFly training Parquet shards found")
    stats.update(revision=info.sha, bytes_requested=0, shards_probed=0, eligible_groups=0)
    fs = HfFileSystem()
    metadata = {}
    scenes = defaultdict(list)

    class Reader(RawIOBase):
        def __init__(self, file):
            self.file = file
            self.tell, self.seek = file.tell, file.seek

        def readable(self):
            return True

        def seekable(self):
            return True

        def read(self, size=-1):
            if size < 0 or stats["bytes_requested"] + size > limit:
                raise ValueError("SegFly parquet_budget_mib exceeded before next range request")
            stats["bytes_requested"] += size
            return self.file.read(size)

    def read(path, group=None, column=None):
        url = f"datasets/{source['dataset']}@{info.sha}/{path}"
        with fs.open(url, "rb", cache_type="none") as file:
            parquet = pq.ParquetFile(Reader(file), metadata=metadata.get(path), pre_buffer=False)
            if group is None:
                return parquet.metadata
            table = parquet.read_row_group(group, [column + ".bytes"], use_threads=False)
            return table.column(column).chunk(0).field("bytes")

    # Use one group per file before revisiting that file to avoid long bursts from a single flight.
    fields = ("scene", "altitude", "modality")
    for j in range(n):
        path = paths[round(j * (len(paths) - 1) / max(1, n - 1))]
        meta = metadata[path] = read(path)
        stats["shards_probed"] += 1
        for group in range(meta.num_row_groups):
            rg = meta.row_group(group)
            cols = {rg.column(i).path_in_schema: rg.column(i).statistics for i in range(rg.num_columns)}
            if any(not cols.get(k) or not cols[k].has_min_max or cols[k].min != cols[k].max
                   or cols[k].null_count != 0 for k in fields):
                continue
            row = {k: cols[k].min for k in fields}
            if _eligible(row, source):
                scenes[row["scene"]].append((group, path, row))
                stats["eligible_groups"] += 1

    @lru_cache(maxsize=1)
    def rgb_group(path, group):
        return read(path, group, "image")

    def image(path, group, index):
        return Image.open(BytesIO(rgb_group(path, group)[index].as_py()))

    def scene_rows(groups):
        for group, path, row in sorted(groups, key=lambda g: g[0]):
            masks = read(path, group, "label")
            for i, mask in enumerate(masks):
                yield dict(row, label=Image.open(BytesIO(mask.as_py())), image=partial(image, path, group, i),
                           _ref=f"{info.sha}:{path}#g{group:04d}:r{i:04d}")

    streams = [scene_rows(groups) for groups in scenes.values()]
    remaining = source["scan_limit"]
    while streams and remaining:
        for stream in streams.copy():
            row = next(stream, None)
            if row is None:
                streams.remove(stream)
                continue
            yield row
            remaining -= 1
            if not remaining:
                break


@dataclass
class _Candidate:
    row: int
    scene: str
    altitude: str
    ref: str
    size: tuple[int, int]
    counts: dict
    present: set
    mask: Path
    image: object


def _inspect_masks(source, mapping, labels, stats, scratch, minimum):
    """Measure coverage in *global* IDs. Merge source classes before applying thresholds."""
    if "parquet_shards" in source:
        stream = segfly_candidates(source, stats)
    else:
        stream = _stream_source(source)
    for offset, row in enumerate(islice(stream, source["scan_limit"])):
        stats["scanned"] += 1
        if not _eligible(row, source):
            stats["skipped"]["filters"] += 1
            continue
        if source.get("max_per_scene") and not row.get("scene"):
            raise ValueError("max_per_scene requires a scene column")
        try:
            image, mask = row[source["image_column"]], row[source["mask_column"]]
        except KeyError as error:
            raise ValueError(f"{source['dataset']}: missing image or mask column {error}") from error
        if image is None or mask is None:
            stats["skipped"]["missing"] += 1
            continue
        ids = _map_mask(mask, *mapping)
        h, w = ids.shape
        if not callable(image):
            if not isinstance(image, Image.Image):
                image = Image.fromarray(np.asarray(image))
            if image.size != (w, h):
                raise ValueError(f"{source['dataset']} row {offset}: image/mask size mismatch")
        if h < minimum[0] or w < minimum[1]:
            raise ValueError(f"{source['dataset']} row {offset}: {(w, h)} too small for patch_size {minimum}")
        # Use strips to bound bincount's temporary int64 copy for high-resolution images.
        hist = sum(np.bincount(ids[y:y+256].ravel(), minlength=256) for y in range(0, h, 256))
        counts = {v.name: int(hist[v.class_id]) for v in labels.labels if hist[v.class_id]}
        counts["ignored"] = int(hist[IGNORE_INDEX])
        stats["pixels_scanned"].update(counts)
        usable = ids.size - counts["ignored"]
        if not usable or usable < source.get("min_labeled_fraction", 0) * ids.size:
            stats["skipped"]["low_coverage"] += 1
            continue
        threshold = source.get("min_class_fraction", 0.01) * ids.size
        present = {name for name, n in counts.items() if name != "ignored" and n >= threshold}
        stats["available_images"].update(sorted(present))
        path = scratch / f"mask-{offset}.png"
        Image.fromarray(ids).save(path, compress_level=1)
        if not callable(image) and source.get("target_images"):
            # Only the SegFly reader can defer RGB reads. Spool other sources to disk.
            img_path = scratch / f"image-{offset}.png"
            image.convert("RGB").save(img_path, compress_level=1)
            image = img_path
        yield _Candidate(offset, row.get("scene", ""), row.get("altitude", ""),
                         row.get("_ref", ""), (w, h), counts, present, path, image)


def _choose(pool, source, accepted):
    """Greedy coverage, subject to a hard per-scene cap. Ties prefer diverse views."""
    targets = source.get("target_images", {})
    cap = source.get("max_per_scene", source["max_images"])
    coverage = Counter(name for c in accepted for name in c.present)
    scenes = Counter(c.scene for c in accepted)
    groups = Counter(c.ref.rpartition(":r")[0] for c in accepted)
    chosen = []
    # Compare fractional class areas once per pair, within the same scene.
    names = sorted({k for c in accepted + pool for k in c.counts})
    areas = {c.row: np.array([c.counts.get(k, 0) for k in names]) / sum(c.counts.values())
             for c in accepted + pool}
    distances = {c.row: 2.0 for c in pool}

    def update_distances(previous):
        for c in pool:
            if previous.scene == c.scene:
                delta = np.abs(areas[c.row] - areas[previous.row]).sum()
                distances[c.row] = min(distances[c.row], delta)

    for c in accepted:
        update_distances(c)
    while pool and len(accepted) + len(chosen) < source["max_images"]:
        def score(c):
            needed = sum(coverage[name] < targets.get(name, 0) for name in c.present)
            new = sum(coverage[name] == 0 for name in c.present)
            group = c.ref.rpartition(":r")[0]
            return needed, -scenes[c.scene], new, groups[group], distances[c.row], -c.row

        best = max((c for c in pool if scenes[c.scene] < cap), key=score, default=None)
        if best is None:
            break
        pool.remove(best)
        chosen.append(best)
        update_distances(best)
        coverage.update(best.present)
        scenes[best.scene] += 1
        groups[best.ref.rpartition(":r")[0]] += 1
    # Avoid repeatedly fetching the same compressed RGB column.
    return sorted(chosen, key=lambda c: c.ref)


def _similar(a, b, threshold):
    """Test small shifts and exposure differences without conflating flat color fields."""
    if np.abs(a.mean(axis=(0, 1)) - b.mean(axis=(0, 1))).max() > 22:
        return False
    crop = a[8:-8, 8:-8]
    if crop.std(axis=(0, 1)).max() < 6:
        return cv2.absdiff(a, b).mean() < 3
    score = cv2.matchTemplate(b, crop, cv2.TM_CCOEFF_NORMED)
    return float(score.max()) >= threshold


def _store_pair(candidate, source, seen, name, folder, writer):
    image = candidate.image
    if isinstance(image, Path):
        with Image.open(image) as f:
            image = f.convert("RGB")
    else:
        image = (image() if callable(image) else image).convert("RGB")
    if image.size != candidate.size:
        raise ValueError(f"{source['dataset']} row {candidate.row}: image/mask size mismatch")
    digest = hashlib.sha256(image.tobytes()).hexdigest()
    if digest in seen:
        return "exact_duplicate"
    thumb = np.asarray(image.resize((80, 80), Image.Resampling.BILINEAR))
    threshold = source.get("near_duplicate_similarity")
    if threshold and any(_similar(thumb, old, threshold) for old in seen.values()):
        return "near_duplicate"
    seen[digest] = thumb
    image.save(folder / "images" / f"{name}.png", compress_level=1)
    candidate.mask.replace(folder / "masks" / f"{name}.png")
    writer.writerow([name, source["dataset"], source["split"], candidate.row, candidate.scene,
                     candidate.altitude, "train", digest, candidate.ref, "|".join(sorted(candidate.present))])
    return None


def _process_source(source, mapping, labels, minimum, *, output=None):
    """A survey selects by masks only. An import also checks RGB similarity and refills gaps."""
    stats = dict(dataset=source["dataset"], scanned=0, skipped=Counter(), scenes=Counter(),
                 available_images=Counter(), pixels_scanned=Counter(), images=Counter(), pixels=Counter())
    stats["global_mapping"] = {
        str(k): {"id": v, "name": labels.labels[v].name} for k, v in mapping[1].items()
    }
    stats["minimum_class_fraction"] = source.get("min_class_fraction", 0.01)
    accepted = []
    requested = source["max_images"]
    base = output[0] if output else None
    with TemporaryDirectory(dir=base) as tmp:
        masks = _inspect_masks(source, mapping, labels, stats, Path(tmp), minimum)
        pooled = "parquet_shards" in source or bool(source.get("target_images"))
        pool = list(masks) if pooled else []
        while len(accepted) < requested:
            if not pooled:
                candidate = next(masks, None)
                if candidate is None:
                    break
                pool = [candidate]
            batch = _choose(pool, source, accepted)
            if not batch:
                stats["skipped"]["scene_limit"] += len(pool)
                if pooled:
                    break
                continue
            for c in batch:
                if output:
                    folder, prefix, writer, seen = output
                    name = f"{prefix}_{len(accepted):06}"
                    reason = _store_pair(c, source, seen, name, folder, writer)
                    if reason:
                        stats["skipped"][reason] += 1
                        continue
                c.image = None
                accepted.append(c)
                stats["images"].update(sorted(c.present))
                stats["pixels"].update(c.counts)
                stats["scenes"][c.scene] += 1
        stats["selected"] = len(accepted)
        stats["references"] = [c.ref or str(c.row) for c in accepted]
        stats["shortfalls"] = {k: n - stats["images"][k] for k, n in source.get("target_images", {}).items()
                               if stats["images"][k] < n}
        if stats["shortfalls"]:
            logger.warning("Unmet image targets for %s: %s", source["dataset"], stats["shortfalls"])
        if output and len(accepted) < requested:
            raise ValueError(f"{source['dataset']}: only {len(accepted)}/{requested} usable pairs. "
                             f"Check filters, class_map, scene cap and scan_limit. Skipped: {stats['skipped']}")
    logger.info("%s: selected %d/%d, scenes %s, classes %s", source["dataset"],
                len(accepted), requested, dict(stats["scenes"]), dict(stats["images"]))
    return stats


def survey_huggingface(project_root: Path, config: dict) -> dict:
    """Inspect SegFly labels without fetching RGB chunks or activating data for training."""
    labels = global_labels(project_root)
    sources = config["huggingface"]["sources"]
    if not sources or any("parquet_shards" not in s for s in sources):
        raise ValueError("--survey-hf requires a mask-first SegFly configuration for every source")
    mappings = [_source_mapping(s, labels) for s in sources]
    training = config["training"]
    minimum = training["patch_size"] if training["input_mode"] == "patch" else (1, 1)
    return {"mode": "mask_only", "global_ids": labels.name_to_id,
            "reports": [_process_source(s, m, labels, minimum) for s, m in zip(sources, mappings)]}


def import_huggingface(project_root: Path, config: dict) -> Path:
    """Publish all sources together, or discard the incomplete import on failure."""
    hf = config["huggingface"]
    if not hf["enabled"]:
        raise ValueError("Set huggingface.enabled to true before using --import-hf")
    labels = global_labels(project_root)
    palette = _palette(labels)
    mappings = [_source_mapping(src, labels) for src in hf["sources"]]
    manifest = external_manifest_path(project_root, config)
    destination = manifest.parent
    if destination.exists():
        pairs = _external_pairs(project_root, config, labels)
        logger.info("Reusing %d imported pairs: %s", len(pairs), manifest)
        return manifest

    train = config["training"]
    minimum = train["patch_size"] if train["input_mode"] == "patch" else [1, 1]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".partial-") as temp:
        folder = Path(temp)
        (folder / "images").mkdir()
        (folder / "masks").mkdir()
        seen, reports = {}, []
        with (folder / "manifest.csv").open("w", encoding="utf8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["source_id", "dataset", "source_split", "row", "scene",
                             "altitude", "split", "image_sha256", "reference", "classes"])
            for i, (source, mapping) in enumerate(zip(hf["sources"], mappings, strict=True)):
                reports.append(_process_source(source, mapping, labels, minimum,
                    output=(folder, f"hf_{destination.name}_{i}", writer, seen)))
        metadata = {"sources": hf["sources"], "palette": palette, "global_ids": labels.name_to_id}
        (folder / "selection.json").write_text(json.dumps(reports, indent=2), encoding="utf8")
        (folder / "import.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")
        folder.rename(destination)
    logger.info("Imported %d image/mask pairs to %s", len(seen), manifest)
    return manifest
