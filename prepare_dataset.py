import logging
from src.logging_config import logged_job
from pathlib import Path
from time import perf_counter
from src.config import load_config

from src.data.file_manager import DatasetFileManager
from src.data.label_manager import LabelManager
from src.data.mask_encoder import MaskEncoder
from src.preprocessing.dataset_analyzer import DatasetAnalyzer

from src.preprocessing.dataset_fingerprint import (
    compute_dataset_fingerprint,
    compute_validation_fingerprint
)

from src.preprocessing.dataset_splitter import split_dataset

from src.preprocessing.dataset_validator import (
    validate_dataset_parallel,
    is_validation_cached,
    save_validation_cache
)

from src.data.metadata import (
    save_classes,
    save_manifest,
    save_dataset_statistics,
    load_dataset_statistics,
    reconstruct_statistics
)

logger = logging.getLogger("segmentation.prepare_dataset")


def main() -> None:

    root = Path(__file__).resolve().parent
    with logged_job(root / "outputs" / "logs" / "prepare_dataset.log"):
        prepare()


def prepare():
    # Define project and dataset paths
    project_root = Path(__file__).resolve().parent

    dataset_root = project_root / "DroneImageDataset"
    training_root = dataset_root / "Dataset/training_set"
    metadata_dir = project_root / "metadata"

    statistics_path = metadata_dir / "dataset_statistics.json"
    validation_path = metadata_dir / "dataset_validation.json"
    manifest_path = metadata_dir / "manifest.csv"

    csv_path = training_root / "gt/semantic/class_dict.csv"

    config = load_config()["preparation"]
    split_seed = config["split_seed"]

    # Initialize file and label managers
    file_manager = DatasetFileManager(
        image_dir=training_root / "images",
        mask_dir=training_root / "gt/semantic/label_images"
    )

    label_manager = LabelManager(csv_path)

    # Match images with their masks
    paired_files = file_manager.collect_files()

    # ==========================================
    # DATASET VALIDATION
    # ==========================================

    start = perf_counter()

    validation_fingerprint = compute_validation_fingerprint(
        paired_files
    )

    if is_validation_cached(
        input_path=validation_path,
        fingerprint=validation_fingerprint
    ):
        logger.info("Validation Cache Hit -> Skipping validation")

    else:
        logger.info("Validation Cache Miss -> Validating dataset")

        validate_dataset_parallel(
            paired_files,
            max_workers=config["validation_workers"]
        )

        save_validation_cache(
            output_path=validation_path,
            fingerprint=validation_fingerprint
        )

    elapsed = perf_counter() - start

    logger.info(f"Validation time: {elapsed:.6f} seconds")

    # ==========================================
    # DATASET SPLITTING
    # ==========================================

    train_pairs, val_pairs, test_pairs = split_dataset(
        paired_files,
        seed=split_seed,
        train_ratio=config["train_ratio"],
        validation_ratio=config["validation_ratio"]
    )

    train_keys = set(train_pairs)
    val_keys = set(val_pairs)
    test_keys = set(test_pairs)

    # Check for overlapping samples
    if (
        train_keys & val_keys
        or val_keys & test_keys
        or train_keys & test_keys
    ):
        raise ValueError("Dataset splits contain overlapping samples")

    # Check original image-mask associations
    if (train_pairs | val_pairs | test_pairs) != paired_files:
        raise ValueError("Dataset split does not match original pairs")

    if not train_pairs or not val_pairs or not test_pairs:
        raise ValueError("Dataset contains an empty split")

    # Build split lookup dictionary
    split_by_image: dict[Path, str] = {
        image: "train"
        for image in train_pairs
    }

    split_by_image.update({
        image: "validation"
        for image in val_pairs
    })

    split_by_image.update({
        image: "test"
        for image in test_pairs
    })

    logger.info("DATASET SPLIT")

    logger.info(f"Split seed: {split_seed}")
    logger.info(f"Train: {len(train_pairs)}")
    logger.info(f"Validation: {len(val_pairs)}")
    logger.info(f"Test: {len(test_pairs)}")
    logger.info("Split validation successful")

    # ==========================================
    # METADATA
    # ==========================================

    save_classes(
        labels=label_manager.labels,
        output_path=metadata_dir / "classes.json"
    )

    save_manifest(
        paired_files=paired_files,
        dataset_root=dataset_root,
        output_path=manifest_path,
        split_by_image=split_by_image
    )

    # ==========================================
    # DATASET STATISTICS
    # ==========================================

    start = perf_counter()

    fingerprint = compute_dataset_fingerprint(
        paired_files,
        label_manager.labels
    )

    logger.debug("Dataset fingerprint: %s", fingerprint)

    cached_data = load_dataset_statistics(
        input_path=statistics_path,
        dataset_fingerprint=fingerprint
    )

    if cached_data is not None:

        logger.info("Cache Hit -> Loading saved statistics")

        total_counts, image_counts = reconstruct_statistics(
            cached_data
        )

    else:

        logger.info("Cache Miss -> Analyzing dataset")

        mask_encoder = MaskEncoder(
            label_manager.color_to_id
        )

        analyzer = DatasetAnalyzer(
            mask_encoder=mask_encoder,
            num_classes=label_manager.num_classes
        )

        total_counts, image_counts = analyzer.analyze(
            paired_files
        )

        save_dataset_statistics(
            labels=label_manager.labels,
            total_counts=total_counts,
            image_counts=image_counts,
            total_images=len(paired_files),
            dataset_fingerprint=fingerprint,
            output_path=statistics_path
        )

    elapsed = perf_counter() - start

    # ==========================================
    # DATASET SUMMARY
    # ==========================================

    total_pixels = int(total_counts.sum())
    total_images = len(paired_files)

    pixel_percentages = total_counts / total_pixels * 100
    image_percentages = image_counts / total_images * 100

    logger.info("DATASET SUMMARY")

    logger.info(f"Total classes: {label_manager.num_classes}")
    logger.info(f"Total pairs: {total_images}")
    logger.info(f"Total pixels: {total_pixels:,}")
    logger.info(f"Statistics processing time: {elapsed:.6f} seconds")

    logger.debug("CLASS DISTRIBUTION")

    logger.debug(
        f"{'ID':<4}"
        f"{'Class Name':<25}"
        f"{'Pixels':>18}"
        f"{'Pixel %':>12}"
        f"{'Images':>10}"
        f"{'Image %':>12}"
    )


    for label in label_manager.labels:

        class_id = label.class_id

        pixel_count = total_counts[class_id]
        pixel_percentage = pixel_percentages[class_id]

        image_count = image_counts[class_id]
        image_percentage = image_percentages[class_id]

        logger.debug(
            f"{class_id:<4}"
            f"{label.name:<25}"
            f"{pixel_count:>18,}"
            f"{pixel_percentage:>11.4f}%"
            f"{image_count:>10}"
            f"{image_percentage:>11.2f}%"
        )


if __name__ == "__main__":
    main()
