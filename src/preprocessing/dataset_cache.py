import logging
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from src.data.image_processor import load_pair
from src.data.mask_encoder import MaskEncoder

logger = logging.getLogger("segmentation.dataset_cache")


CACHE_VERSION = 1


def get_cache_fingerprint(
        samples: dict[str, list[tuple[Path, Path]]],
        color_to_id: dict,
        image_size: tuple[int, int]
) -> str:

    source_files = []

    for split, pairs in sorted(samples.items()):

        for image_path, mask_path in pairs:

            image_stat = image_path.stat()
            mask_stat = mask_path.stat()

            source_files.append({
                "split": split,
                "image": str(image_path.resolve()),
                "image_size": image_stat.st_size,
                "image_mtime": image_stat.st_mtime_ns,
                "mask": str(mask_path.resolve()),
                "mask_size": mask_stat.st_size,
                "mask_mtime": mask_stat.st_mtime_ns
            })

    fingerprint_data = {
        "version": CACHE_VERSION,
        "image_size": image_size,
        "color_to_id": sorted(color_to_id.items()),
        "source_files": source_files
    }

    serialized = json.dumps(
        fingerprint_data,
        sort_keys=True
    ).encode("utf-8")

    return hashlib.sha256(serialized).hexdigest()

def prepare_sample(
        image_path: Path,
        mask_path: Path,
        mask_encoder: MaskEncoder,
        image_size: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:

    image, mask = load_pair(
        image_path,
        mask_path
    )

    height, width = image_size

    image = cv2.resize(
        image,
        (width, height),
        interpolation=cv2.INTER_AREA
    )

    mask = cv2.resize(
        mask,
        (width, height),
        interpolation=cv2.INTER_NEAREST
    )

    class_mask = mask_encoder.encode(mask)

    return image, class_mask

def build_dataset_cache(
        samples: dict[str, list[tuple[Path, Path]]],
        color_to_id: dict,
        cache_root: Path,
        image_size: tuple[int, int] = (512, 768)
) -> dict[str, list[tuple[Path, Path]]]:

    fingerprint = get_cache_fingerprint(
        samples,
        color_to_id,
        image_size
    )

    height, width = image_size

    cache_dir = (
        cache_root /
        f"{height}x{width}_{fingerprint}"
    )

    cache_dir.mkdir(parents=True, exist_ok=True)

    complete_marker = cache_dir / "complete"

    cached_samples = {
        split: [] for split in samples
    }

    # Determine cached file paths

    for split, pairs in samples.items():

        split_dir = cache_dir / split

        for index in range(len(pairs)):

            cached_image_path = (
                split_dir / f"{index:04d}_image.npy"
            )

            cached_mask_path = (
                split_dir / f"{index:04d}_mask.npy"
            )

            cached_samples[split].append((
                cached_image_path,
                cached_mask_path
            ))

    # Check existing cache

    cache_exists = (
        complete_marker.exists()
        and all(
            image_path.exists() and mask_path.exists()
            for pairs in cached_samples.values()
            for image_path, mask_path in pairs
        )
    )

    if cache_exists:
        logger.info("Dataset Cache Hit")
        return cached_samples

    logger.info("Dataset Cache Miss")

    complete_marker.unlink(missing_ok=True)

    mask_encoder = MaskEncoder(color_to_id)

    total_samples = sum(
        len(pairs) for pairs in samples.values()
    )

    processed = 0

    # Build cache

    for split, pairs in samples.items():

        split_dir = cache_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)

        for index, (image_path, mask_path) in enumerate(pairs):

            image, class_mask = prepare_sample(
                image_path,
                mask_path,
                mask_encoder,
                image_size
            )

            if np.any(class_mask < 0):
                raise ValueError(
                    f"Unknown class ID: {mask_path}"
                )

            cached_image_path, cached_mask_path = (
                cached_samples[split][index]
            )

            np.save(
                cached_image_path,
                image,
                allow_pickle=False
            )

            np.save(
                cached_mask_path,
                class_mask,
                allow_pickle=False
            )

            processed += 1

            if processed % 10 == 0:
                logger.debug(
                    f"Cached: {processed}/{total_samples}"
                )

    complete_marker.touch()

    logger.info("Dataset Cache Completed")

    return cached_samples