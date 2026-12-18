import random
from pathlib import Path

import numpy as np
import torch

from torch.utils.data import Dataset


class SegmentationDataset(Dataset):

    def __init__(
            self,
            samples: list[tuple[Path, Path]],
            augment: bool = False
    ):

        self._samples = samples
        self._augment = augment

    def __len__(self) -> int:

        return len(self._samples)

    def __getitem__(
            self,
            index: int
    ) -> tuple[torch.Tensor, torch.Tensor]:

        image_path, mask_path = self._samples[index]

        image = np.load(
            image_path,
            allow_pickle=False
        )

        class_mask = np.load(
            mask_path,
            allow_pickle=False
        )

        if self._augment:

            # Horizontal Flip

            if random.random() < 0.5:

                image = np.flip(image, axis=1)
                class_mask = np.flip(class_mask, axis=1)

            # Vertical Flip

            if random.random() < 0.5:

                image = np.flip(image, axis=0)
                class_mask = np.flip(class_mask, axis=0)

        image = np.ascontiguousarray(image)
        class_mask = np.ascontiguousarray(class_mask)

        image_tensor = (
            torch.from_numpy(image)
            .permute(2, 0, 1)
            .float()
        )

        image_tensor /= 255.0

        mask_tensor = torch.from_numpy(
            class_mask
        ).long()

        return image_tensor, mask_tensor