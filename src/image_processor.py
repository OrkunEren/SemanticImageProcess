from pathlib import Path

import cv2
import numpy as np

from numpy.typing import NDArray


def read_image(path: Path) -> NDArray[np.uint8]:

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(f"Cannot read image: {path}")

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def read_mask(path: Path) -> NDArray[np.uint8]:

    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    if mask is None:
        raise ValueError(f"Cannot read mask: {path}")

    if mask.ndim != 3:
        raise ValueError(
            f"Expected 3 dimensions, got {mask.ndim}: {path}"
        )

    if mask.shape[-1] != 3:
        raise ValueError(
            f"Expected 3 channels, got {mask.shape[-1]}: {path}"
        )

    if mask.dtype != np.uint8:
        raise ValueError(
            f"Expected uint8, got {mask.dtype}: {path}"
        )

    return cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)


def load_pair(
    image_path: Path,
    mask_path: Path
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:

    image = read_image(image_path)
    mask = read_mask(mask_path)

    if image.shape[:2] != mask.shape[:2]:
        raise ValueError(
            f"Image and mask dimensions do not match: "
            f"Image={image.shape}, Mask={mask.shape}, "
            f"Path={mask_path}"
        )

    return image, mask