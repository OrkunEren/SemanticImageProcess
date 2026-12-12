import hashlib
import json
from pathlib import Path
from dataclasses import asdict
from .label_manager import Label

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