"""One versioned global mask per labelled photo. Original source masks stay untouched."""
import csv
import hashlib
import io
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import yaml
from PIL import Image

from . import config_dir
from .config import _ConfigLoader
from .data_io import GLOBAL_CSV, IGNORE_INDEX, LabelManager, MaskEncoder, global_labels

logger = logging.getLogger("segmentation.prepare_dataset")
SOURCES = ("DroneImageDataset", "MESSI", "UAVid")
SPLITS = ("train", "validation", "test", "reserve")
POOL_FILE = "label_pool.yml"
OUTPUT = Path("datasets/global")
# Frozen pilot files use the original DroneImageDataset vocabulary.
REVIEW_PERSON = 15
REVIEW_CAR = 17


def _csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _schema(root):
    directory = root / "datasets"
    base = global_labels(root)

    if base.labels != LabelManager(directory / SOURCES[0] / "metadata/class_dict.csv").labels:
        raise ValueError("Source RGB palette and class_dict.csv disagree")

    conf = yaml.load((config_dir(root) / POOL_FILE).read_text(encoding="utf8"), Loader=_ConfigLoader)

    if set(conf) != {"classes", "groups", *SOURCES}:
        raise ValueError("Unexpected label pool sections")

    csv_text = io.StringIO(newline="")
    writer = csv.writer(csv_text, lineterminator="\n")
    writer.writerow(["id", "name", "r", "g", "b"])

    for i, row in sorted(conf["classes"].items()):
        if type(i) is not int or len(row) != 4:
            raise ValueError(f"Bad global class {i}")
        writer.writerow([i, *row])

    with TemporaryDirectory() as temp:
        path = Path(temp) / GLOBAL_CSV
        path.write_bytes(csv_text.getvalue().encode())
        labels = global_labels(path.parent)

    native = LabelManager(directory / "MESSI/metadata/classes.csv", require_ids=True)
    palette = [channel for c in native.labels for channel in c.color]
    names = {SOURCES[0]: {c.class_id: c.name for c in base.labels},
             "MESSI": {c.class_id: c.name for c in native.labels},
             "UAVid": {int(k): v for k, v in json.loads(
                 (directory / "UAVid/metadata/id2label.json").read_bytes()).items()}}

    maps = {}
    ids = labels.name_to_id

    for source, table in names.items():
        if table != {i: row[0] for i, row in conf[source].items()}:
            raise ValueError(f"{source}: source IDs or names differ from label_pool.yml")

        lut = np.full(256, 254, dtype=np.uint8)
        lut[IGNORE_INDEX] = IGNORE_INDEX

        for i, (_, target) in conf[source].items():
            if target is not None and target not in ids:
                raise ValueError(f"{source}: unknown target {target}")
            lut[i] = IGNORE_INDEX if target is None else ids[target]
        maps[source] = lut

    mapped = {int(i) for lut in maps.values() for i in lut if i < 254}

    if mapped != set(ids.values()):
        raise ValueError("Every output class must have a source label")

    if (base.name_to_id["car"] != REVIEW_CAR or base.name_to_id["person"] != REVIEW_PERSON or
            maps[SOURCES[0]][REVIEW_CAR] != ids["vehicle"] or
            maps[SOURCES[0]][REVIEW_PERSON] != ids["person"]):
        raise ValueError("Review vocabulary differs from the source mapping")

    groups = {ids[parent]: tuple(ids[n] for n in children) for parent, children in conf["groups"].items()}

    for parent, children in groups.items():
        if not children or len(set(children)) != len(children) or parent in children:
            raise ValueError(f"Invalid coarse class group {parent}")
    return labels, csv_text.getvalue().encode(), maps, palette, groups


def _catalog(root):
    """Validate the source split, paths and uniqueness before opening any mask."""
    rows = _csv(root / "datasets/pairs.csv")
    seen = set()

    for r in rows:
        source, split, key = r["source"], r["split"], r["id"]
        if source not in SOURCES or split not in SPLITS or not key or key in seen:
            raise ValueError(f"Invalid source, split or duplicate key: {source}/{split}/{key}")
        seen.add(key)

        if Path(key).name != key or key in (".", "..") or "\\" in key or ":" in key:
            raise ValueError(f"Unsafe key: {key}")
        prefix = f"{source}/{split}/"

        if (r["mask"] != prefix + f"masks/{key}.png" or
                r["photo"] not in {prefix + f"images/{key}{ext}" for ext in (".png", ".jpg", ".JPG")}):
            raise ValueError(f"Invalid pair paths: {key}")

    if not rows:
        raise ValueError("Empty source catalog")
    return rows


def training_scenes(root):
    """Use flight IDs where available. Unlinked images form independent groups."""
    return {root / "datasets" / r["photo"]: (r["source"], r.get("group") or r["id"])
            for r in _catalog(root) if r["split"] == "train"}


def _reviews(root, rows):
    """Only the two reviewed target classes can override a raw mask."""
    path = root / "datasets/review_50.csv"
    pilot = {r["photo"]: r for r in rows if r.get("pilot_key")}
    if not pilot and not path.exists():
        return {}
    result = {}

    for row in _csv(path):
        orig = pilot.get(row["photo"])
        if not orig or orig["split"] != "train" or row["key"] != orig["pilot_key"] or orig["mask"] != row["mask"]:
            raise ValueError("Review does not match the training catalog")
        file = (path.parent / row["prior_mask"]).resolve()
        if not file.is_relative_to((root / "external_data").resolve()) or file.parent.name != "masks":
            raise ValueError("Unexpected review mask location")
        if row["photo"] in result:
            raise ValueError("Duplicate review")
        result[row["photo"]] = (file, _sha(file.read_bytes()))

    if result.keys() != pilot.keys():
        raise ValueError("Missing review mask")
    return result


def _signature(root, reviews):
    settings = config_dir(root)
    items = [settings / GLOBAL_CSV, settings / POOL_FILE, root / "datasets/pairs.csv",
             root / "datasets/MESSI/metadata/classes.csv", root / "datasets/UAVid/metadata/id2label.json"]
    checks = [_sha(p.read_bytes()) for p in items]
    checks.extend(f"{k}:{v[1]}" for k, v in sorted(reviews.items()))
    return _sha(("pool-v2\n" + "\n".join(checks)).encode())


def _counts(array):
    # Keep each floating-point OpenCV histogram below 2**24 pixels for exact counts.
    return sum(cv2.calcHist([strip], [0], None, [256], [0, 256]).ravel().astype(np.int64)
               for strip in np.array_split(array, 2))


def _convert(data, source, rgb_encoder, maps, palette, review=None):
    if source == SOURCES[0]:
        bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8:
            raise ValueError("Expected a source RGB mask")
        raw = rgb_encoder.encode(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).astype(np.uint8)
        return cv2.LUT(raw, maps[source])
    with Image.open(io.BytesIO(data)) as im:
        if im.format != "PNG" or im.mode != ("P" if source == "MESSI" else "L"):
            raise ValueError(f"{source}: incorrect mask format")
        if source == "MESSI" and im.getpalette()[:len(palette)] != palette:
            raise ValueError("Unexpected MESSI palette")
        raw = np.asarray(im)
    ids = cv2.LUT(raw, maps[source])
    if cv2.minMaxLoc(ids)[1] >= 254 and np.any(ids == 254):
        raise ValueError(f"{source}: unrecognized source ID")
    if review is not None:
        path, sha = review
        payload = path.read_bytes()
        if _sha(payload) != sha:
            raise ValueError("Review changed during conversion")
        prior = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_UNCHANGED)
        if prior is None or prior.dtype != np.uint8 or prior.shape != ids.shape:
            raise ValueError("Invalid review mask")
        # Verified cars already belong to vehicle. Do not write legacy 17 (now pole).
        vehicle = maps[SOURCES[0]][REVIEW_CAR]
        person = maps[SOURCES[0]][REVIEW_PERSON]
        if (np.any((prior == REVIEW_CAR) & (ids != vehicle)) or
                np.any((prior == REVIEW_PERSON) & (ids != person))):
            raise ValueError("Review contradicts the source car/person regions")
        ids[(ids == person) & (prior != REVIEW_PERSON)] = IGNORE_INDEX
    return ids


def prepare_global(root: Path, workers=3, *, destination=None):
    """Build one independent snapshot. Incomplete directories are never published."""
    out = destination or root / OUTPUT
    rows = _catalog(root)
    reviews = _reviews(root, rows)
    labels, csv_bytes, maps, palette, _ = _schema(root)
    encoder = MaskEncoder(global_labels(root).color_to_id)
    signature = _signature(root, reviews)
    if out.exists():
        load_global(root, directory=out, verify=True)
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".global-") as tmp:
        folder = Path(tmp)
        (folder / GLOBAL_CSV).write_bytes(csv_bytes)
        (folder / POOL_FILE).write_bytes((config_dir(root) / POOL_FILE).read_bytes())
        for source, split in {(r["source"], r["split"]) for r in rows}:
            (folder / source / split / "masks").mkdir(parents=True)

        def convert(row):
            data = (root / "datasets" / row["mask"]).read_bytes()
            if _sha(data) != row["mask_sha256"]:
                raise ValueError(f"Source mask changed: {row['mask']}")
            photo = root / "datasets" / row["photo"]
            ids = _convert(data, row["source"], encoder, maps, palette, reviews.get(row["photo"]))
            shape = int(row["height"]), int(row["width"])
            with Image.open(photo) as image:
                if image.size != shape[::-1] or ids.shape != shape:
                    raise ValueError(f"Mismatched dimensions: {photo}")
            target = folder / row["mask"]
            ok, encoded = cv2.imencode(".png", ids, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not ok or not np.array_equal(ids, cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)):
                raise ValueError(f"Could not encode {target}")
            target.write_bytes(encoded.tobytes())
            counts = _counts(ids)
            if counts.sum() != ids.size or counts[labels.num_classes:255].any():
                raise ValueError(f"Invalid converted pixels: {target}")
            return _sha(encoded), counts

        totals = {}
        with (folder / "manifest.csv").open("w", encoding="utf8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["source", "split", "id", "photo", "mask", "sha256", "pixels", "ignored", "classes"])

            with ThreadPoolExecutor(max_workers=min(6, max(1, workers))) as pool:
                for i, (r, (sha, counts)) in enumerate(zip(rows, pool.map(convert, rows), strict=True), 1):
                    present = "|".join(str(j) for j in np.flatnonzero(counts[:labels.num_classes]))
                    writer.writerow([r["source"], r["split"], r["id"], r["photo"], "global/" + r["mask"],
                                     sha, counts.sum(), counts[IGNORE_INDEX], present])
                    key = f"{r['source']}/{r['split']}"
                    n, pixels, frames = totals.get(key, (0, 0, 0))
                    totals[key] = n + 1, pixels + counts, frames + (counts > 0).astype(np.int64)
                    if i % 100 == 0 or i == len(rows):
                        stream.flush()
                        logger.info("Global masks: %d/%d", i, len(rows))

        stats = {k: {"pairs": n, "pixels": p.tolist()[:labels.num_classes], "ignored": int(p[255]),
                     "frames": f.tolist()[:labels.num_classes]} for k, (n, p, f) in totals.items()}

        report = dict(signature=signature, pairs=len(rows), reviews=len(reviews), classes=labels.num_classes,
                      manifest_sha256=_sha((folder / "manifest.csv").read_bytes()), statistics=stats)

        (folder / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        folder.rename(out)
    return out


def load_global(root: Path, *, directory=None, verify=False, training_only=False):
    """Read generated IDs. Source splits are immutable and reserve is never a training input."""
    folder = directory or root / OUTPUT
    if not (folder / "summary.json").is_file():
        raise FileNotFoundError("Run python prepare_dataset.py --prepare-global first")
    report = json.loads((folder / "summary.json").read_bytes())
    labels, csv_bytes, _, _, groups = _schema(root)
    sources = _catalog(root)

    if (report["classes"] != labels.num_classes or report["pairs"] != len(sources) or
            report["signature"] != _signature(root, _reviews(root, sources)) or
            _sha((folder / "manifest.csv").read_bytes()) != report["manifest_sha256"] or
            (folder / GLOBAL_CSV).read_bytes() != csv_bytes or
            (folder / POOL_FILE).read_bytes() != (config_dir(root) / POOL_FILE).read_bytes()):
        raise ValueError("Global dataset changed. Keep this snapshot separate and rebuild it.")
    samples = {split: [] for split in SPLITS[:3]}

    for row, raw in zip(_csv(folder / "manifest.csv"), sources, strict=True):
        if (any(row[k] != raw[k] for k in ("source","id","photo","split")) or
                row["mask"] != "global/" + raw["mask"]):
            raise ValueError("Global manifest and source catalog differ")
        if training_only and row["split"] not in ("train", "validation"):
            continue
        photo = root / "datasets" / raw["photo"]
        mask = folder / raw["mask"]
        if not photo.is_file() or not mask.is_file():
            raise FileNotFoundError(f"Missing photo or global mask for {row['id']}")
        if (verify or row["split"] in ("train", "validation")) and _sha(mask.read_bytes()) != row["sha256"]:
            raise ValueError(f"Global mask changed: {mask}")
        if row["split"] in samples:
            samples[row["split"]].append((photo, mask))
    return labels, samples, groups
