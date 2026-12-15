from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from .image_processor import load_pair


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
            print(
                f"Validated: {index}/{total_pairs}",
                flush=True
            )

    print(f"Dataset validation completed: {total_pairs} pairs")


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
                print(
                    f"Validated: {completed}/{total_pairs}",
                    flush=True
                )

    print(f"Dataset validation completed: {total_pairs} pairs")