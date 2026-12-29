"""Image pairs, palettes, scene grouping and frozen dataset manifests."""
import csv
import hashlib
import json
import logging
import random
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import PROJECT_ROOT, config_dir


def scene_links_path(root: Path) -> Path:
    """Older projects kept the reviewed photo links next to the Python modules."""
    settings = config_dir(root)
    return (root / "src" if settings == root else settings) / "scene_links.csv"


logger = logging.getLogger("segmentation.data")
RGB = tuple[int, int, int]
LINKS = scene_links_path(PROJECT_ROOT)
IGNORE_COLOR = (255, 0, 255)
IGNORE_INDEX = 255
GLOBAL_CSV = Path("class_dict.csv")


# Keep the native label in the low five bits so each dataset has its own ID range.
NATIVE_OFFSETS = {"D": 0, "M": 32, "U": 64}


def code(source_label: str) -> int:
    """Encode a DroneImageDataset, MESSI or UAVid label, e.g. M07 becomes 39."""
    prefix, number = source_label[:1], source_label[1:]
    limits = {"D": 23, "M": 15, "U": 7}
    if (prefix not in limits or len(number) != 2 or not number.isdecimal()
            or int(number) > limits[prefix]):
        raise ValueError(f"Invalid native label {source_label!r}")
    return NATIVE_OFFSETS[prefix] + int(number)


def offsets(length, size, *, stride=None):
    """Shift the last tile inward so no pixels at the image edge are dropped."""
    if not 0 < size <= length:
        raise ValueError(f"Patch dimension {size} is invalid for axis of length {length}")
    if stride is None:
        stride = size
    if not 0 < stride <= size:
        raise ValueError("Stride must be positive and cannot leave gaps")
    starts = list(range(0, length - size + 1, stride))
    if starts[-1] != length - size:
        starts.append(length - size)
    return starts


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
    """Load the original RGB palette shared by legacy training and source decoding."""
    return LabelManager(config_dir(project_root) / GLOBAL_CSV, require_ids=True)


def weights_from_counts(counts: np.ndarray, cap: float) -> np.ndarray:
    """Apply the same capped logarithmic weighting to every training vocabulary."""
    if not counts.any():
        raise ValueError("No training pixels")

    weights = np.ones(len(counts), dtype=np.float32)
    present = counts > 0
    weights[present] = np.minimum(cap, 1 + np.log10(counts.max() / counts[present]))
    return weights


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


def _index_files(directory, extensions):
    if not directory.is_dir():
        raise NotADirectoryError(directory)
    paths = {}
    for path in directory.rglob("*"):
        if path.is_file() and path.suffix.lower() in extensions:
            if path.stem in paths:
                raise ValueError(f"Duplicate file: {path}")
            paths[path.stem] = path
    return paths


def collect_pairs(image_dir: Path, mask_dir: Path):
    """Pair legacy photos and masks by their unique filename stems."""
    images = _index_files(image_dir, {".jpg", ".jpeg"})
    masks = _index_files(mask_dir, {".png"})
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


def external_palette(labels):
    if IGNORE_COLOR in labels.color_to_id:
        raise ValueError(f"RGB {IGNORE_COLOR} is reserved for ignored external pixels")
    return {label.name: list(label.color) for label in labels.labels}


def external_pairs(project_root, config, labels):
    manifest = external_manifest_path(project_root, config)
    folder = manifest.parent
    if not manifest.is_file():
        raise FileNotFoundError("Run python prepare_dataset.py --import-hf for this configuration")
    meta = json.loads((folder / "import.json").read_text(encoding="utf8"))
    sources = config["huggingface"]["sources"]
    if (meta["sources"] != sources or meta["palette"] != external_palette(labels)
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
        extra = external_pairs(project_root, config, label_manager)
        samples["train"].extend(extra)
        logger.info("Added %d local Hugging Face samples to training", len(extra))
    return samples
