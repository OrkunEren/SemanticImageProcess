import numpy as np
from numpy import dtypes

color_to_id = {
    (255, 0, 0): 0,
    (0, 255, 0): 1,
    (0, 0, 255): 2
}

mask = np.array([
    [[255, 0, 0], [0, 255, 0], [255, 0, 0]],
    [[0, 0, 255], [255, 0, 0], [0, 255, 0]],
    [[0, 255, 0], [0, 0, 255], [255, 0, 0]]
], dtype=np.uint8)


lut = np.full(2**24,-1,dtype=np.int32)

for color,class_id in color_to_id.items():
    r,g,b = color
    lut[r<< 16| g << 8 | b] = class_id


result_mask = (
    mask[...,0].astype(np.uint32) << 16|
    mask[...,1].astype(np.uint32) << 8|
    mask[...,2].astype(np.uint32)
   )
result = lut[result_mask]

invalid_count = np.count_nonzero(result == -1)

if invalid_count > 0:
    raise ValueError(
        f"{invalid_count} invalid pixels found"
    )

print(result)

print(result_mask)
print(result_mask.shape)
print(result_mask.dtype)
print(result_mask.strides)
print(result_mask.nbytes)
print(lut.nbytes)