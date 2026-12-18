from torch.utils.data import Dataset
import torch
from pathlib import Path
from src.data.mask_encoder import MaskEncoder
from src.data.image_processor import load_pair
import csv
import cv2
import random

class SegmentationDataset(Dataset):
    def __init__(
            self,
            samples: list[tuple[Path, Path]],
            mask_encoder: MaskEncoder,
            image_size: tuple[int, int] = (512, 768),
            augment: bool = False
    ):

        self._mask_encoder = mask_encoder
        self._samples = samples
        self._image_size = image_size
        self._augment = augment
    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int):
        image_path, mask_path = self._samples[index]
        image,mask = load_pair(image_path, mask_path)

        height, width = self._image_size

        image = cv2.resize(
            image,
            (width, height),
            interpolation=cv2.INTER_AREA
        )

        mask = cv2.resize(
            mask,
            (width, height),
            interpolation=cv2.INTER_NEAREST
        )

        if self._augment:
            if random.random() < 0.5:
                image = cv2.flip(image, 1)
                mask = cv2.flip(mask, 1)

            if random.random() < 0.5:
                image = cv2.flip(image, 0)
                mask = cv2.flip(mask, 0)

        class_mask = self._mask_encoder.encode(mask)

        image_tensor = torch.from_numpy(image)
        image_tensor = image_tensor.permute(2, 0, 1)
        image_tensor = image_tensor.float()
        image_tensor /= 255.0

        mask_tensor = torch.from_numpy(class_mask).long()

        return image_tensor, mask_tensor