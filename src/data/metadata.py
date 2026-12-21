import logging
import json
from pathlib import Path
from dataclasses import asdict
from tkinter.filedialog import Open

from .label_manager import Label
from numpy.typing import NDArray
import numpy as np
import csv

logger = logging.getLogger("segmentation.metadata")

def save_manifest(
        paired_files: dict[Path, Path],
        dataset_root: Path,
        output_path: Path,
        split_by_image: dict[Path, str],
) -> None:

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open(
        mode="w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "sample_id",
                "source_id",
                "image_path",
                "mask_path",
                "split"
            ]
        )

        writer.writeheader()

        for sample_id, (image, mask) in enumerate(
            paired_files.items()
        ):

            writer.writerow({
                "sample_id": sample_id,

                "source_id": image.stem,

                "image_path": image.relative_to(
                    dataset_root
                ).as_posix(),

                "mask_path": mask.relative_to(
                    dataset_root
                ).as_posix(),

                "split": split_by_image[image]
            })


def save_classes(
        labels: tuple[Label, ...],
        output_path: Path
) -> None:

    data = {
        "schema_version": 1,
        "classes":[
            asdict(label) for label in labels
        ]
    }

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if output_path.exists():

        with output_path.open(
                mode="r",
                encoding="utf-8"
        ) as file:

            existing_data = json.load(file)

        new_data = json.loads(json.dumps(data))

        if existing_data != new_data:
            raise ValueError(
                "Saved class definitions do not match CSV"
            )

        logger.info("Metadata.py -> Class definitions already saved")

        return

    with output_path.open(
        mode="x",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
        )
    logger.info("Metadata.py -> Saved new class definitions")


def save_dataset_statistics(
        labels: tuple[Label, ...],
        total_counts: NDArray[np.int64],
        image_counts: NDArray[np.int64],
        total_images: int,
        dataset_fingerprint: str,
        output_path: Path,
) -> None:

    classes = []

    for label in labels:
        class_id = label.class_id

        classes.append({
            "class_id": class_id,
            "name": label.name,
            "pixel_count": int(total_counts[class_id]),
            "image_count": int(image_counts[class_id])
        })

    data = {
        "schema_version": 2,
        "dataset_fingerprint": dataset_fingerprint,
        "total_images": total_images,
        "total_pixels": int(total_counts.sum()),
        "num_classes": len(classes),
        "classes": classes
    }

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open(
            mode="w",
            encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )

    logger.info("Metadata.py -> Saved dataset statistics")

def load_dataset_statistics(
        input_path: Path,
        dataset_fingerprint: str,
) -> dict | None:
    if not input_path.exists():
        return None

    with input_path.open(
        mode="r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    if data.get("schema_version") != 2:
        return None

    if data.get("dataset_fingerprint") != dataset_fingerprint:
        return None

    return data

def reconstruct_statistics(
        data: dict,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:

    num_classes = data["num_classes"]

    total_counts = np.zeros(num_classes, dtype=np.int64)
    image_counts = np.zeros(num_classes, dtype=np.int64)

    for class_data in data["classes"]:
        class_id = class_data["class_id"]

        total_counts[class_id] = class_data["pixel_count"]
        image_counts[class_id] = class_data["image_count"]

    return total_counts, image_counts

def load_manifest(
        manifest_path: Path,
        dataset_root: Path,
) -> dict[str, list[tuple[Path, Path]]]:

    samples: dict[str, list[tuple[Path, Path]]] = {
        "train": [],
        "validation": [],
        "test": []
    }

    with open(manifest_path, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:

            split = row["split"]

            image_path = dataset_root / row["image_path"]
            mask_path = dataset_root / row["mask_path"]

            samples[split].append((image_path, mask_path))

    return samples

