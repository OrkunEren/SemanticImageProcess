from torch import nn

from .simple_cnn import SimpleCNN
from .unet import UNet


def build_model(name: str, num_classes: int) -> nn.Module:
    models = {"SimpleCNN": SimpleCNN, "UNet": UNet}
    if name not in models:
        raise ValueError(f"Unknown segmentation model: {name}")
    return models[name](num_classes=num_classes)
