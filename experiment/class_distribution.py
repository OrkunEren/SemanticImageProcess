import numpy as np

mask_1 = np.array([
    [0, 0, 1],
    [2, 2, 3]
], dtype=np.int8)

mask_2 = np.array([
    [0, 1, 1],
    [1, 4, 4]
], dtype=np.int8)

mask_3 = np.array([
    [2, 2, 2],
    [3, 3, 4]
], dtype=np.int8)

masks = [mask_1, mask_2, mask_3]

num_classes = 5
image_counts = np.zeros(num_classes, dtype=np.int64)
total_counts = np.zeros(num_classes, dtype=np.int64)

for mask in masks:
    one_d_array = np.ravel(mask)

    counts = np.bincount(
        one_d_array,
        minlength=num_classes
    )

    total_counts += counts
    image_counts += (counts > 0)


print(total_counts)
print(total_counts.sum())
print(image_counts)

percentence = total_counts / total_counts.sum() * 100
print(percentence)