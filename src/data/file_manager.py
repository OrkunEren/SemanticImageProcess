from pathlib import Path


class DatasetFileManager:

    def __init__(
            self,
            image_dir: Path,
            mask_dir: Path,
    ) -> None:
        self._image_dir = image_dir
        self._mask_dir = mask_dir

        self.validate_directories()

    def validate_directories(self) -> None:
        for directory in (self._image_dir, self._mask_dir):
            if not directory.is_dir():
                raise NotADirectoryError(directory)

    @staticmethod
    def _index_files(
            directory: Path,
            extensions: set[str]
    ) -> dict[str,Path]:

        indexed_files: dict[str,Path] = {}

        for file in directory.rglob("*"):

            if not file.is_file():
                continue

            if file.suffix.lower() not in extensions:
                continue

            if file.stem in indexed_files:
                raise ValueError(f"Duplicate file: {file}")

            indexed_files[file.stem] = file

        return indexed_files

    def collect_files(self) -> dict[Path,Path]:

        images = self._index_files(
            self._image_dir, {".jpg", ".jpeg"}
        )

        masks = self._index_files(
            self._mask_dir, {".png"}
        )

        if not images or not masks:
            raise ValueError("Dataset is empty")

        missing_masks = images.keys() - masks.keys()
        missing_images = masks.keys() - images.keys()

        if missing_masks or missing_images:
            raise ValueError(
                f"Missing masks: {missing_masks}\n"
                f"Missing images: {missing_images}"
            )

        return {
            images[stem]: masks[stem]
            for stem in sorted(images.keys())
        }