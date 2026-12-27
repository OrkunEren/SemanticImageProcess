"""Prepare the original data, rebuild scene links, or import external training pairs."""
import argparse
import csv
import hashlib
import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from src.config import load_config, logged_job
from src.label_pool import prepare_global
from src.data_io import (
    LINKS, DatasetFileManager, MaskEncoder, import_huggingface, global_labels, survey_huggingface,
    load_dataset_statistics, load_pair, read_mask, reconstruct_statistics,
    save_classes, save_dataset_statistics, save_manifest, split_dataset,
)

ROOT = Path(__file__).resolve().parent
VALIDATION_VERSION = 2
logger = logging.getLogger("segmentation.prepare_dataset")


def _extract_features(image_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")
    points, descriptors = cv2.SIFT_create(nfeatures=350).detectAndCompute(image, None)
    return np.float32([point.pt for point in points]), descriptors


def _match_count(matcher, left, right):
    """Count well-distributed inliers of a plausible scene-to-scene transform."""
    a, desc_a = left
    b, desc_b = right
    if desc_a is None or desc_b is None or len(desc_b) < 2:
        return 0
    matches = [
        first for first, second in matcher.knnMatch(desc_a, desc_b, k=2)
        if first.distance < 0.75 * second.distance
    ]
    if len(matches) < 8:
        return 0

    src = a[[match.queryIdx for match in matches]]
    dst = b[[match.trainIdx for match in matches]]
    transform, mask = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=4)
    if transform is None or not 0.4 < np.linalg.norm(transform[0, :2]) < 2.5:
        return 0
    inliers = mask.ravel() > 0
    distinct = {match.trainIdx for match, ok in zip(matches, inliers) if ok}
    if len(distinct) < 8 or cv2.contourArea(cv2.convexHull(src[inliers])) <= 2500:
        return 0
    return int(inliers.sum())


def build_scene_links(image_dir: Path, target: Path) -> None:
    """Only called via the explicit --build-scene-links command."""
    images = sorted(path for path in image_dir.rglob("*")
                    if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"})
    if not images or len({image.stem for image in images}) != len(images):
        raise ValueError(f"Expected non-empty image directory with unique names: {image_dir}")

    def match_scene(i):
        matcher = cv2.BFMatcher()
        links = []
        for j in range(i):
            count = _match_count(matcher, features[i], features[j])
            if count:
                links.append((images[i].stem, images[j].stem, count))
        return links

    tmp = target.with_suffix(".tmp")
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(6) as pool:
            features = list(pool.map(_extract_features, images))
        with ThreadPoolExecutor(8) as pool, tmp.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            for links in pool.map(match_scene, reversed(range(len(images)))):
                writer.writerows(links)
            # Keep isolated images in the reviewed membership too.
            writer.writerows((image.stem, image.stem, 0) for image in images)
        tmp.replace(target)
    finally:
        cv2.setNumThreads(threads)
        tmp.unlink(missing_ok=True)
    logger.info("Scene links saved for %d images in %s", len(images), target)


def _file_metadata(path):
    stat = path.stat()
    return dict(file_path=path.as_posix(), file_size=stat.st_size,
                last_change_time=stat.st_mtime_ns)


def compute_validation_fingerprint(paired_files):
    if not paired_files:
        raise ValueError("No paired files found")
    hasher = hashlib.sha256()
    for image, mask in sorted(paired_files.items()):
        pair = {"image": _file_metadata(image), "mask": _file_metadata(mask)}
        hasher.update(json.dumps(pair, sort_keys=True).encode("utf-8"))
    return hasher.hexdigest()


def compute_dataset_fingerprint(paired_files, labels):
    if not paired_files:
        raise ValueError("No paired files found")
    hasher = hashlib.sha256()
    label_data = [asdict(label) for label in sorted(labels, key=lambda item: item.class_id)]
    hasher.update(json.dumps(label_data, sort_keys=True).encode("utf-8"))
    for path in sorted(paired_files.values()):
        # Preserve the existing statistics cache's serialized representation.
        hasher.update(json.dumps(_file_metadata(path), sort_keys=True, indent=4).encode("utf-8"))
    return hasher.hexdigest()


def is_validation_cached(input_path, fingerprint):
    try:
        data = json.loads(input_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (isinstance(data, dict) and data.get("validated") is True
            and data.get("version") == VALIDATION_VERSION
            and data.get("fingerprint") == fingerprint)


def _validate_pair(image, mask):
    # Don't retain the potentially large RGB arrays in worker futures.
    load_pair(image, mask)


def validate_dataset_parallel(paired_files, max_workers=8):
    if not paired_files:
        raise ValueError("There are no paired files")
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        tasks = [executor.submit(_validate_pair, *pair) for pair in paired_files.items()]
        for i, task in enumerate(as_completed(tasks), 1):
            task.result()
            if i % 10 == 0:
                logger.debug("Validated %d/%d", i, len(tasks))


def _validate(paired_files, path, workers):
    fingerprint = compute_validation_fingerprint(paired_files)
    if is_validation_cached(path, fingerprint):
        logger.info("Validation cache hit")
        return
    validate_dataset_parallel(paired_files, workers)
    data = dict(fingerprint=fingerprint, version=VALIDATION_VERSION, validated=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=4), encoding="utf-8")


def _assign_splits(paired_files, config):
    groups = split_dataset(
        paired_files, seed=config["split_seed"], train_ratio=config["train_ratio"],
        validation_ratio=config["validation_ratio"],
    )
    assignments = {}
    for split, pairs in zip(("train", "validation", "test"), groups, strict=True):
        if not pairs:
            raise ValueError(f"Empty {split} split")
        for image, mask in pairs.items():
            if image in assignments or paired_files.get(image) != mask:
                raise ValueError(f"Duplicate or mismatched pair: {image}")
            assignments[image] = split
        logger.info("%s pairs: %d", split, len(pairs))
    if len(assignments) != len(paired_files):
        raise ValueError("Missing pairs in dataset split")
    return assignments


def _statistics(paired_files, labels, path):
    fingerprint = compute_dataset_fingerprint(paired_files, labels.labels)
    saved = load_dataset_statistics(path, fingerprint)
    if saved is not None:
        logger.info("Statistics cache hit")
        return reconstruct_statistics(saved)

    encoder = MaskEncoder(labels.color_to_id)
    total_counts = np.zeros(labels.num_classes, dtype=np.int64)
    image_counts = np.zeros_like(total_counts)
    for index, mask_path in enumerate(paired_files.values(), 1):
        mask = encoder.encode(read_mask(mask_path))
        counts = np.bincount(mask.ravel(), minlength=labels.num_classes)
        total_counts += counts
        image_counts += counts > 0
        if index % 10 == 0:
            logger.debug("Analyzed %d/%d", index, len(paired_files))
    save_dataset_statistics(
        labels=labels.labels, total_counts=total_counts, image_counts=image_counts,
        total_images=len(paired_files), dataset_fingerprint=fingerprint, output_path=path,
    )
    return total_counts, image_counts


def prepare():
    dataset = ROOT / "DroneImageDataset"
    training = dataset / "Dataset/training_set"
    metadata = ROOT / "metadata"
    config = load_config()["preparation"]
    labels = global_labels(ROOT)
    pairs = DatasetFileManager(training / "images", training / "gt/semantic/label_images").collect_files()

    start = perf_counter()
    _validate(pairs, metadata / "dataset_validation.json", config["validation_workers"])
    logger.info("Validation completed in %.2fs", perf_counter() - start)
    assignments = _assign_splits(pairs, config)
    save_classes(labels.labels, metadata / "classes.json")
    save_manifest(pairs, dataset, metadata / "manifest.csv", assignments)

    start = perf_counter()
    pixels, images = _statistics(pairs, labels, metadata / "dataset_statistics.json")
    total = int(pixels.sum())
    logger.info("%d classes, %d pairs, %s pixels. Statistics completed in %.2fs",
                labels.num_classes, len(pairs), f"{total:,}", perf_counter() - start)
    logger.debug("%-4s%-25s%18s%12s%10s%12s", "ID", "Class name", "Pixels", "Pixel %", "Images", "Image %")
    for label in labels.labels:
        i = label.class_id
        logger.debug("%-4d%-25s%18s%11.4f%%%10d%11.2f%%", i, label.name,
                     f"{pixels[i]:,}", pixels[i] * 100 / total, images[i], images[i] * 100 / len(pairs))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--prepare-global", action="store_true",
                         help="Convert and verify the three local sources without changing their masks.")
    actions.add_argument("--build-scene-links", action="store_true",
                         help="Rebuild the original scene groups only, without changing the split.")
    actions.add_argument("--import-hf", action="store_true",
                         help="Import configured Hugging Face training samples separately.")
    actions.add_argument("--survey-hf", action="store_true",
                         help="Read SegFly masks only and estimate class coverage, without importing.")
    args = parser.parse_args(argv)
    with logged_job(ROOT / "outputs/logs/prepare_dataset.log"):
        if args.build_scene_links:
            build_scene_links(ROOT / "DroneImageDataset/Dataset/training_set/images", LINKS)
        elif args.import_hf:
            import_huggingface(ROOT, load_config())
        elif args.survey_hf:
            report = survey_huggingface(ROOT, load_config())
            output = ROOT / "outputs/hf-survey.json"
            output.write_text(json.dumps(report, indent=2), encoding="utf-8")
            logger.info("Wrote mask survey to %s", output)
        elif args.prepare_global or load_config()["training"]["dataset_mode"] == "global":
            logger.info("Global dataset ready at %s", prepare_global(ROOT))
        else:
            prepare()


if __name__ == "__main__":
    main()
