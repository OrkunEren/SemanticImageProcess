import hashlib
import json
from pathlib import Path
from dataclasses import asdict
from src.data.label_manager import Label

def compute_dataset_fingerprint(
        paired_files: dict[Path, Path],
        labels: tuple[Label,...]
) -> str:
    if not paired_files:
        raise ValueError("No paired files found")
    hasher = hashlib.sha256()

    sorted_labels = sorted(
        labels,
        key=lambda label: label.class_id
    )

    label_data = [asdict(label) for label in sorted_labels]

    serialized_label_data = json.dumps(
        label_data,
        sort_keys=True
    )

    hasher.update(serialized_label_data.encode("utf-8"))
    sorted_masks = sorted(paired_files.values())

    for mask_path in sorted_masks:
        stat = mask_path.stat()

        stat_dict = {
            "file_path": mask_path.as_posix(),
            "file_size": stat.st_size,
            "last_change_time": stat.st_mtime_ns
        }

        serialized_data =  json.dumps(stat_dict, sort_keys=True, indent=4)
        hasher.update(serialized_data.encode("utf-8"))

    return hasher.hexdigest()

def _get_file_metadata(path: Path) -> dict:
    stat = path.stat()

    return {
        "file_path": path.as_posix(),
        "file_size": stat.st_size,
        "last_change_time": stat.st_mtime_ns
    }

def compute_validation_fingerprint(
        paired_files: dict[Path, Path]
) -> str:

    if not paired_files:
        raise ValueError("No paired files found")

    hasher = hashlib.sha256()

    for image_path, mask_path in sorted(paired_files.items()):

        pair_data = {
            "image": _get_file_metadata(image_path),
            "mask": _get_file_metadata(mask_path)
        }

        serialized_data = json.dumps(
            pair_data,
            sort_keys=True
        )

        hasher.update(serialized_data.encode("utf-8"))

    return hasher.hexdigest()