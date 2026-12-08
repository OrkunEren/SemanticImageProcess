import json
from pathlib import Path
from dataclasses import asdict
from .label_manager import Label
import csv

def save_manifest(
        paired_files: dict[Path, Path],
        dataset_root : Path,
        output_path : Path,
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
                "mask_path"
            ]
        )

        writer.writeheader()

        for sample_id, (image, mask) in enumerate(paired_files.items()):
            writer.writerow({
                "sample_id": sample_id,
                "source_id": image.stem,
                "image_path": image.relative_to(
                    dataset_root
                ).as_posix(),
                "mask_path": mask.relative_to(
                    dataset_root
                ).as_posix()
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

        print("Metadata.py -> Class definitions already saved")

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
    print("Metadata.py -> Saved new class definitions")