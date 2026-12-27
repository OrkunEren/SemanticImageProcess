"""Segmentation architectures and checkpoint I/O."""
from pathlib import Path

import torch
from torch import nn
from torch.amp import GradScaler
from torch.nn import functional as F
from torch.optim import Optimizer


class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, num_classes, kernel_size=1)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        return self.conv3(x)


def double_conv(inputs: int, outputs: int) -> nn.Sequential:
    # GroupNorm works independently of the training batch size.
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
        nn.GroupNorm(8, outputs),
        nn.ReLU(inplace=True),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
        nn.GroupNorm(8, outputs),
        nn.ReLU(inplace=True),
    )


class UpBlock(nn.Module):
    def __init__(self, inputs: int, outputs: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(inputs, outputs, 2, stride=2)
        self.conv = double_conv(2 * outputs, outputs)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        return self.conv(torch.cat((skip, x), dim=1))


class UNet(nn.Module):
    def __init__(self, num_classes: int, base_channels: int = 32):
        super().__init__()
        self.base_channels = base_channels
        c = base_channels
        self.pool = nn.MaxPool2d(2)
        self.enc1 = double_conv(3, c)
        self.enc2 = double_conv(c, 2 * c)
        self.enc3 = double_conv(2 * c, 4 * c)
        self.enc4 = double_conv(4 * c, 8 * c)
        self.bottleneck = double_conv(8 * c, 16 * c)
        self.dec4 = UpBlock(16 * c, 8 * c)
        self.dec3 = UpBlock(8 * c, 4 * c)
        self.dec2 = UpBlock(4 * c, 2 * c)
        self.dec1 = UpBlock(2 * c, c)
        self.head = nn.Conv2d(c, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        height, width = x.shape[-2:]
        # Keep skip connections aligned across four pooling operations.
        if height % 16 or width % 16:
            x = F.pad(x, (0, -width % 16, 0, -height % 16), mode="replicate")
        a = self.enc1(x)
        b = self.enc2(self.pool(a))
        c = self.enc3(self.pool(b))
        d = self.enc4(self.pool(c))
        x = self.bottleneck(self.pool(d))
        x = self.dec4(x, d)
        x = self.dec3(x, c)
        x = self.dec2(x, b)
        x = self.dec1(x, a)
        return self.head(x)[..., :height, :width]


def build_model(name: str, num_classes: int, base_channels: int = 32) -> nn.Module:
    if name == "UNet":
        return UNet(num_classes=num_classes, base_channels=base_channels)
    if name == "SimpleCNN":
        return SimpleCNN(num_classes=num_classes)
    raise ValueError(f"Unknown segmentation model: {name}")


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optimizer,
    scaler: GradScaler,
    epoch: int,
    train_loss: float,
    val_loss: float,
    val_metrics: dict,
    best_miou: float,
    **state,
) -> None:
    """Replace a checkpoint only after its full payload has been written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        **state,
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_metrics": val_metrics,
        "best_miou": best_miou,
    }
    if hasattr(model, "base_channels"):
        checkpoint["base_channels"] = model.base_channels

    tmp = path.with_suffix(".tmp")
    torch.save(checkpoint, tmp)
    tmp.replace(path)


def load_checkpoint(
    path: Path,
    model: nn.Module,
    device: torch.device,
    optimizer: Optimizer | None = None,
    scaler: GradScaler | None = None,
) -> dict:
    """Restore a model and, when resuming, training state from the same run."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    saved_model = checkpoint.get("model_name")
    if saved_model and saved_model != type(model).__name__:
        raise ValueError(f"Checkpoint contains {saved_model}, requested {type(model).__name__}")

    if hasattr(model, "base_channels"):
        # Legacy UNet checkpoints always used 32 base channels.
        width = checkpoint.get("base_channels", 32)
        if width != model.base_channels:
            raise ValueError(
                f"Checkpoint requires base_channels={width}, requested {model.base_channels}"
            )

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scaler is not None and scaler.is_enabled() and checkpoint.get("scaler_state_dict"):
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
    return checkpoint


def initialize_from_checkpoint(path: Path, model: nn.Module, labels) -> None:
    """Seed a new run using model weights only, with the same semantic output order."""
    if not path.is_file():
        raise FileNotFoundError(path)
    # A normal run stores checkpoints inside <run>/checkpoints/. Also allow
    # a standalone weights file with a companion class dictionary beside it.
    directory = path.parent
    if directory.name == "checkpoints":
        directory = directory.parent
    labels.check_snapshot(directory)
    load_checkpoint(path, model, torch.device("cpu"))
    if any(not torch.isfinite(t).all().item() for t in model.state_dict().values()):
        raise ValueError("init_checkpoint contains non-finite model parameters")
