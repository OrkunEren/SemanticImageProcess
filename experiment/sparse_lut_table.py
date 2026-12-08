import numpy as np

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

packed_colors = []
class_ids = []

for color,class_id in color_to_id.items():
    r,g,b = color

    packed_color = (r << 16) | (g << 8) | b
    packed_colors.append(packed_color)
    class_ids.append(class_id)

packed_colors = np.array(packed_colors,dtype=np.uint32)
class_ids = np.array(class_ids,dtype=np.int32)

order = np.argsort(packed_colors)
packed_colors = packed_colors[order]
class_ids = class_ids[order]

result_mask = (
    mask[...,0].astype(np.uint32) << 16|
    mask[...,1].astype(np.uint32) << 8|
    mask[...,2].astype(np.uint32)
   )
indices = np.searchsorted(packed_colors,result_mask )
class_mask = class_ids[indices]
print(class_mask)
print("Table bytes:", packed_colors.nbytes + class_ids.nbytes)

print("Indices dtype:", indices.dtype)
print("Indices bytes:", indices.nbytes)

print("Class mask bytes:", class_mask.nbytes)