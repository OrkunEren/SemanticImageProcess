"""Optional Hugging Face survey and import. Training uses frozen local files."""
import csv
import hashlib
import json
import logging
from collections import Counter
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from .data_io import (
    IGNORE_INDEX, _pack, external_manifest_path, external_pairs, external_palette, global_labels,
)

logger = logging.getLogger("segmentation.data")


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
    palette = external_palette(labels)
    mappings = [_source_mapping(src, labels) for src in hf["sources"]]
    manifest = external_manifest_path(project_root, config)
    destination = manifest.parent
    if destination.exists():
        pairs = external_pairs(project_root, config, labels)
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
