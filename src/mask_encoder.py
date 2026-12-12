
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

        self._lut = self._build_lut(color_to_id)

    @staticmethod
    def _build_lut(
            color_to_id: dict[RGB, int],
    ) -> NDArray[np.int8]:
        lut = np.full(
            2**24,
            -1,
            dtype=np.int8,
        )

        for color,class_id in color_to_id.items():
            if class_id <0 or class_id >127:
                raise ValueError("class_id must be in [0, 127]")

            r,g,b = color

            ## Bit packing
            packed_color = (r << 16) | (g << 8) | b
            lut[packed_color] = class_id

        return lut

    @staticmethod
    def _pack_mask(
            mask: NDArray[np.uint8],
    ) -> NDArray[np.uint32]:

        red = mask[..., 0].astype(np.uint32)
        green = mask[..., 1].astype(np.uint32)
        blue = mask[..., 2].astype(np.uint32)

        packed_mask = (red << 16) | (green << 8) | blue
        return packed_mask

    def encode(
            self,
            mask: NDArray[np.uint8],
    )-> NDArray[np.int8]:
        if mask is None:
            raise ValueError("mask cannot be None")
        if mask.ndim != 3:
            raise ValueError("mask must be 3D")
        if mask.shape[-1] != 3:
            raise ValueError("mask must have 3 channels")
        if mask.dtype != np.uint8:
            raise ValueError("mask dtype must be uint8")
        if mask.size == 0:
            raise ValueError("mask cannot be empty")

        packed_mask = self._pack_mask(mask)

        class_mask = self._lut[packed_mask]

        invalid_count = np.count_nonzero(class_mask == -1)

        if invalid_count > 0:
            raise ValueError(
                f"{invalid_count} invalid pixels found"
            )

        return class_mask

