
from pathlib import Path

from src.file_manager import DatasetFileManager
from src.label_manager import LabelManager
from src.metadata import save_classes, save_manifest
from src.mask_encoder import MaskEncoder
from src.image_processor import load_pair
from time import perf_counter
import numpy as np


def main() -> None:

    project_root = Path(__file__).resolve().parent

    dataset_root = project_root / "DroneImageDataset"
    training_root = dataset_root / "Dataset/training_set"

    metadata_dir = project_root / "metadata"

    file_manager = DatasetFileManager(
        image_dir=training_root / "images",
        mask_dir=training_root / "gt/semantic/label_images"
    )

    csv_path = training_root / "gt/semantic/class_dict.csv"

    label_manager = LabelManager(csv_path)

    paired_files = file_manager.collect_files()

    image_path, mask_path = next(
        iter(paired_files.items())
    )

    image, mask = load_pair(image_path, mask_path)

    mask_encoder = MaskEncoder(label_manager.color_to_id)

    start = perf_counter()

    current_mask = mask_encoder.encode(mask)

    ended = perf_counter()
    elapsed = ended - start
    print(f"Elapsed time: {elapsed:.4f} seconds")

    print(
        f"\nCurrent mask shape: {current_mask.shape}"
        f"\nCurrent mask dtype: {current_mask.dtype} "
        f"\nCurrent mask bytes: {current_mask.nbytes}"
    )

    print(f"\nClasses: {np.unique(current_mask)}")


    save_classes(
        labels=label_manager.labels,
        output_path=metadata_dir / "classes.json"
    )

    save_manifest(
        paired_files=paired_files,
        dataset_root=dataset_root,
        output_path=metadata_dir / "manifest.csv"
    )

    print(f"Total classes: {label_manager.num_classes}")
    print(f"Total pairs: {len(paired_files)}")


if __name__ == "__main__":
    main()
