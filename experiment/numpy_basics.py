import numpy as np

mask = np.array([
    [[255, 0, 0], [0, 255, 0], [255, 0, 0]],
    [[0, 0, 255], [255, 0, 0], [0, 255, 0]],
    [[0, 255, 0], [0, 0, 255], [255, 0, 0]]
], dtype=np.uint8)

color_to_id = {
    (255, 0, 0): 0,
    (0, 255, 0): 1,
    (0, 0, 255): 2
}

height, width, channels = mask.shape

class_mask = np.full(
    (height, width),
    -1,
    dtype=np.int32
)
mask[0, 0] = (120, 50, 80)
for color, class_id in color_to_id.items():

    bool_array = np.all(mask == color, axis=-1)

    class_mask[bool_array] = class_id

has_invalid_pixels = np.any(class_mask == -1)

if has_invalid_pixels:
    raise ValueError("Invalid mask")

print(class_mask)