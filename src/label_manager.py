
import csv
from pathlib import Path
from dataclasses import dataclass


RGB = tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class Label:
    class_id: int
    name: str
    color: RGB


class LabelManager:

    def __init__(self, csv_path: Path) -> None:

        self._csv_path = csv_path
        self._labels = self._read_labels()

        self._color_to_id: dict[RGB, int] = {
            label.color: label.class_id
            for label in self._labels
        }

    def _read_labels(self) -> tuple[Label, ...]:

        labels: list[Label] = []

        used_colors: set[RGB] = set()
        used_names: set[str] = set()

        with self._csv_path.open(
            mode="r",
            encoding="utf-8-sig",
            newline=""
        ) as csv_file:

            reader = csv.DictReader(
                csv_file,
                skipinitialspace=True
            )

            required_columns = {"name", "r", "g", "b"}

            if not required_columns.issubset(
                reader.fieldnames or []
            ):
                raise ValueError("Invalid CSV columns")

            for class_id, row in enumerate(reader):

                name = (row["name"] or "").strip()

                if not name:
                    raise ValueError("Empty label name")

                try:
                    color = (
                        int(row["r"]),
                        int(row["g"]),
                        int(row["b"])
                    )

                except (ValueError, TypeError) as error:
                    raise ValueError(
                        f"Invalid RGB value at line {reader.line_num}"
                    ) from error

                if any(c < 0 or c > 255 for c in color):
                    raise ValueError(
                        f"Invalid RGB color: {color}"
                    )

                if color in used_colors:
                    raise ValueError(
                        f"Duplicate color: {color}"
                    )

                if name in used_names:
                    raise ValueError(
                        f"Duplicate label: {name}"
                    )

                label = Label(
                    class_id=class_id,
                    name=name,
                    color=color
                )

                labels.append(label)

                used_colors.add(color)
                used_names.add(name)

        if not labels:
            raise ValueError("No labels found")

        return tuple(labels)

    @property
    def labels(self) -> tuple[Label, ...]:
        return self._labels

    @property
    def num_classes(self) -> int:
        return len(self._labels)

    @property
    def color_to_id(self) -> dict[RGB, int]:
        return self._color_to_id.copy()
