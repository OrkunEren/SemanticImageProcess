from pathlib import Path
import torch
from src.data.image_processor import read_image , read_mask

project_root = Path(__file__).resolve().parent.parent

image_path = (
    project_root
    / "DroneImageDataset"
    / "Dataset"
    / "training_set"
    / "images"
    / "000.jpg"
)
mask_path = (
    project_root
    / "DroneImageDataset"
    / "Dataset"
    / "training_set"
    / "gt"
    / "semantic"
    / "label_images"
    / "000.png"

)

image_array = read_image(image_path)
mask_array = read_mask(image_path)


tensor = torch.from_numpy(image_array).float()
tensor = tensor.permute(2, 0, 1)

tensor /= 255

print("Shape:", tensor.shape)
print("Dtype:", tensor.dtype)
print("Stride:", tensor.stride())
print("Device:", tensor.device)
print("Min:", tensor.min().item())
print("Max:", tensor.max().item())
print("Contiguous:", tensor.is_contiguous())
print("Memory:", tensor.numel() * tensor.element_size())


