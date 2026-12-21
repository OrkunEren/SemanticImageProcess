import random
import cv2
from pathlib import Path

import numpy as np
import torch

from torch.utils.data import Dataset, get_worker_info


class SegmentationDataset(Dataset):

    def __init__(
            self,
            samples: list[tuple[Path, Path]],
            augment: bool = False
    ):

        self._samples = samples
        self._augment = augment
        self._epoch_seed = None

    def __len__(self) -> int:

        return len(self._samples)

    def __getitem__(
            self,
            index: int | tuple[int, int, int]
    ) -> tuple[torch.Tensor, torch.Tensor]:

        if isinstance(index, tuple):
            index, base, epoch_seed = index
            if self._epoch_seed != epoch_seed:
                worker = get_worker_info()
                # Augmentations use Python random. Reset once per epoch per worker.
                random.seed(base + worker.id if worker else epoch_seed)
                self._epoch_seed = epoch_seed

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

            h, w = class_mask.shape
            if random.random() < 0.5:
                turns = random.choice((1, 3))
                image = np.rot90(image, turns)
                class_mask = np.rot90(class_mask, turns)

            # Crop to the original aspect ratio before resizing.
            height, width = class_mask.shape
            scale = min(height / h, width / w) * random.uniform(0.85, 1.0)
            ch, cw = max(1, round(h * scale)), max(1, round(w * scale))
            y = random.randint(0, height - ch)
            x = random.randint(0, width - cw)
            crop = np.s_[y:y + ch, x:x + cw]
            image = cv2.resize(image[crop], (w, h), interpolation=cv2.INTER_LINEAR)
            class_mask = cv2.resize(class_mask[crop].astype(np.uint8), (w, h),
                                    interpolation=cv2.INTER_NEAREST)
            gain = random.uniform(0.85, 1.15)
            image = np.clip(image.astype(np.float32) * gain, 0, 255).astype(np.uint8)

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