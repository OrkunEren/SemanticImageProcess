import logging
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from src.data.image_processor import load_pair
import json

logger = logging.getLogger("segmentation.dataset_validator")

VALIDATION_VERSION = 2


def validate_dataset(
        paired_files: dict[Path, Path]
) -> None:

    if not paired_files:
        raise ValueError("There are no paired files")

    total_pairs = len(paired_files)

    for index, (image_path, mask_path) in enumerate(
            paired_files.items(), start=1
    ):
        load_pair(image_path, mask_path)

        if index % 10 == 0:
            logger.debug(
                f"Validated: {index}/{total_pairs}"
            )

    logger.info(f"Dataset validation completed: {total_pairs} pairs")


def _validate_pair(
        image_path: Path,
        mask_path: Path
) -> None:
    load_pair(image_path, mask_path)


def validate_dataset_parallel(
        paired_files: dict[Path, Path],
        max_workers: int = 8
) -> None:

    if not paired_files:
        raise ValueError("There are no paired files")

    total_pairs = len(paired_files)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:

        futures = []

        # Submit validation tasks
        for image_path, mask_path in paired_files.items():
            future = executor.submit(
                _validate_pair,
                image_path,
                mask_path
            )

            futures.append(future)

        # Track completed tasks
        for completed, future in enumerate(
                as_completed(futures), start=1
        ):
            future.result()

            if completed % 10 == 0 or completed == total_pairs:
                logger.debug(
                    f"Validated: {completed}/{total_pairs}"
                )

    logger.info(f"Dataset validation completed: {total_pairs} pairs")

def is_validation_cached(
        input_path: Path,
        fingerprint: str
) -> bool:

    try:
        with input_path.open("r", encoding="utf-8") as file:
            cached_data = json.load(file)

    except (OSError, ValueError):
        return False

    if not isinstance(cached_data, dict):
        return False

    return (
        cached_data.get("fingerprint") == fingerprint
        and cached_data.get("version") == VALIDATION_VERSION
        and cached_data.get("validated") is True
    )
def save_validation_cache(
        output_path: Path,
        fingerprint: str
) -> None:

    data = {
        "fingerprint": fingerprint,
        "version": VALIDATION_VERSION,
        "validated": True
    }

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)