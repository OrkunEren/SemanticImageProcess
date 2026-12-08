
import numpy as np
from numpy.typing import NDArray
from .label_manager import RGB


class MaskEncoder:
    def __init__(
            self,
            color_to_id: dict[RGB, int],
    ) -> None:
        if not color_to_id:
            raise ValueError("color_to_id cannot be empty")
        self._color_to_id: dict[RGB, int] = color_to_id.copy()

    def encode(
            self,
            mask: NDArray[np.uint8],
    ) -> NDArray[np.int32]:
        if mask is None:
            raise ValueError(f"Expected a uint8 image, got None")

        if mask.shape[-1] != 3:
            raise ValueError(
                f"Expected 3 channels, got {mask.shape[-1]}"
            )

        if mask.dtype != np.uint8:
            raise ValueError(f"Expected a uint8 image, got {mask.dtype}")

        if mask.size == 0:
            raise ValueError("Mask cannot be empty")

        class_mask = np.full(
            mask.shape[:2],
            -1,
            dtype=np.int32
        )

        for color,class_id in self._color_to_id.items():
            matching_pixels = np.all(mask == color, axis=-1)
            class_mask[matching_pixels] = class_id

        invalid_count = np.count_nonzero(class_mask == -1)

        if invalid_count > 0:
            raise ValueError(
                f"{invalid_count} invalid pixels found"
            )

        return class_mask