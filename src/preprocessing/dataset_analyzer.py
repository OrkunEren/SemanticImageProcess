import logging

import numpy as np
from pathlib import Path
from numpy.typing import NDArray
from src.data.mask_encoder import MaskEncoder
from src.data.image_processor import read_mask

logger = logging.getLogger("segmentation.dataset_analyzer")


class DatasetAnalyzer:

    def __init__(
            self,
            mask_encoder: MaskEncoder,
            num_classes: int,
    ) -> None:
        if num_classes < 1:
            raise ValueError("Number of classes must be greater than 0")

        self._mask_encoder = mask_encoder
        self._num_classes = num_classes

    def analyze(
            self,
            paired_files: dict[Path, Path],
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:

        if not paired_files:
            raise ValueError("paired_files cannot be empty")

        total_counts = np.zeros(
            self._num_classes,
            dtype=np.int64
        )

        image_counts = np.zeros(
            self._num_classes,
            dtype=np.int64
        )

        for index, mask_path in enumerate(
                paired_files.values(), start=1
        ):
            mask = read_mask(mask_path)
            class_mask = self._mask_encoder.encode(mask)

            counts = np.bincount(
                class_mask.ravel(),
                minlength=self._num_classes
            )

            total_counts += counts
            image_counts += (counts > 0)

            if index % 10 == 0:
                logger.debug(
                    f"Processed: {index}/{len(paired_files)}"
                )

        return total_counts, image_counts
