import numpy as np

mask = np.array([
    [[255, 0, 0], [0, 255, 0], [255, 0, 0]],
    [[0, 0, 255], [255, 0, 0], [0, 255, 0]],
    [[0, 255, 0], [0, 0, 255], [255, 0, 0]]
], dtype=np.uint8)

r = mask[...,0]
g = mask[...,1]
b = mask[...,2]

print(r.dtype)

red = r.astype(np.uint32)
green = g.astype(np.uint32)
blue = b.astype(np.uint32)

result = red << 16 | green << 8 | blue
print(result)
print(result.shape)
print(result.dtype)
print(result.strides)
print(result.nbytes)