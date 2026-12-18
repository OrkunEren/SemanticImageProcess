import torch
from torch import nn
from torch.utils.data import DataLoader

from src.training.metrics import SegmentationMetrics


def validation_step(
        model: nn.Module,
        images: torch.Tensor,
        masks: torch.Tensor,
        loss_function: nn.Module,
        device: torch.device,
        metrics: SegmentationMetrics,
        use_amp: bool = False
) -> float:

    images = images.to(device, non_blocking=True)
    masks = masks.to(device, non_blocking=True)

    with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp and device.type == "cuda"
    ):

        predictions = model(images)

        loss = loss_function(predictions, masks)

    predicted_masks = predictions.argmax(dim=1)

    metrics.update(
        predictions=predicted_masks,
        targets=masks
    )

    return loss.item()


@torch.inference_mode()
def validate_epoch(
        model: nn.Module,
        data_loader: DataLoader,
        loss_function: nn.Module,
        device: torch.device,
        num_classes: int,
        use_amp: bool = False
) -> tuple[float, dict]:

    model.eval()

    metrics = SegmentationMetrics(
        num_classes=num_classes,
        device=device
    )

    total_loss = 0.0
    total_samples = 0

    for images, masks in data_loader:

        loss = validation_step(
            model=model,
            images=images,
            masks=masks,
            loss_function=loss_function,
            device=device,
            metrics=metrics,
            use_amp=use_amp
        )

        batch_size = images.size(0)

        total_loss += loss * batch_size
        total_samples += batch_size

    average_loss = total_loss / total_samples

    results = metrics.compute()

    return average_loss, results