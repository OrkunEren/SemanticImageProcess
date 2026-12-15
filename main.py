
from pathlib import Path
from time import perf_counter

from src.file_manager import DatasetFileManager
from src.label_manager import LabelManager
from src.mask_encoder import MaskEncoder
from src.dataset_analyzer import DatasetAnalyzer
from src.dataset_fingerprint import (
    compute_dataset_fingerprint,
    compute_validation_fingerprint
)


from src.dataset_validator import (
    validate_dataset_parallel,
    is_validation_cached,
    save_validation_cache
)

from src.metadata import (
    save_classes,
    save_manifest,
    save_dataset_statistics,
    load_dataset_statistics,
    reconstruct_statistics
)


def main() -> None:

    # Define project and dataset paths
    project_root = Path(__file__).resolve().parent

    dataset_root = project_root / "DroneImageDataset"
    training_root = dataset_root / "Dataset/training_set"
    metadata_dir = project_root / "metadata"

    statistics_path = metadata_dir / "dataset_statistics.json"
    csv_path = training_root / "gt/semantic/class_dict.csv"

    # Initialize file and label managers
    file_manager = DatasetFileManager(
        image_dir=training_root / "images",
        mask_dir=training_root / "gt/semantic/label_images"
    )

    validation_path = metadata_dir / "dataset_validation.json"

    label_manager = LabelManager(csv_path)

    # Match images with their masks
    paired_files = file_manager.collect_files()

    start = perf_counter()

    validation_fingerprint = compute_validation_fingerprint(
        paired_files
    )

    if is_validation_cached(
            input_path=validation_path,
            fingerprint=validation_fingerprint
    ):
        print("Validation Cache Hit -> Skipping validation")

    else:
        print("Validation Cache Miss -> Validating dataset")

        validate_dataset_parallel(
            paired_files,
            max_workers=8
        )

        save_validation_cache(
            output_path=validation_path,
            fingerprint=validation_fingerprint
        )

    elapsed = perf_counter() - start

    print(f"Validation time: {elapsed:.6f} seconds")

    # Save and verify dataset metadata
    save_classes(
        labels=label_manager.labels,
        output_path=metadata_dir / "classes.json"
    )

    save_manifest(
        paired_files=paired_files,
        dataset_root=dataset_root,
        output_path=metadata_dir / "manifest.csv"
    )

    # Start measuring statistics processing time
    start = perf_counter()

    # Generate a fingerprint for the current dataset
    fingerprint = compute_dataset_fingerprint(
        paired_files,
        label_manager.labels
    )

    print("Dataset fingerprint:", fingerprint)

    # Try to load previously saved statistics
    cached_data = load_dataset_statistics(
        input_path=statistics_path,
        dataset_fingerprint=fingerprint
    )

    if cached_data is not None:

        # Cache hit: reuse existing statistics
        print("Cache Hit -> Loading saved statistics")

        total_counts, image_counts = reconstruct_statistics(
            cached_data
        )

    else:

        # Cache miss: analyze the dataset again
        print("Cache Miss -> Analyzing dataset")

        # Initialize the mask encoder
        mask_encoder = MaskEncoder(
            label_manager.color_to_id
        )

        # Initialize the dataset analyzer
        analyzer = DatasetAnalyzer(
            mask_encoder=mask_encoder,
            num_classes=label_manager.num_classes
        )

        # Calculate pixel and image counts
        total_counts, image_counts = analyzer.analyze(
            paired_files
        )

        # Save the new statistics with the fingerprint
        save_dataset_statistics(
            labels=label_manager.labels,
            total_counts=total_counts,
            image_counts=image_counts,
            total_images=len(paired_files),
            dataset_fingerprint=fingerprint,
            output_path=statistics_path
        )

    elapsed = perf_counter() - start

    # Calculate dataset statistics
    total_pixels = int(total_counts.sum())
    total_images = len(paired_files)

    pixel_percentages = total_counts / total_pixels * 100
    image_percentages = image_counts / total_images * 100

    # Print dataset summary
    print("\n========== DATASET SUMMARY ==========\n")

    print(f"Total classes: {label_manager.num_classes}")
    print(f"Total pairs: {total_images}")
    print(f"Total pixels: {total_pixels:,}")
    print(f"Statistics processing time: {elapsed:.6f} seconds")

    # Print class distribution table
    print("\n========== CLASS DISTRIBUTION ==========\n")

    print(
        f"{'ID':<4}"
        f"{'Class Name':<25}"
        f"{'Pixels':>18}"
        f"{'Pixel %':>12}"
        f"{'Images':>10}"
        f"{'Image %':>12}"
    )

    print("-" * 81)

    # Print statistics for each class
    for label in label_manager.labels:

        class_id = label.class_id

        pixel_count = total_counts[class_id]
        pixel_percentage = pixel_percentages[class_id]

        image_count = image_counts[class_id]
        image_percentage = image_percentages[class_id]

        print(
            f"{class_id:<4}"
            f"{label.name:<25}"
            f"{pixel_count:>18,}"
            f"{pixel_percentage:>11.4f}%"
            f"{image_count:>10}"
            f"{image_percentage:>11.2f}%"
        )


if __name__ == "__main__":
    main()
