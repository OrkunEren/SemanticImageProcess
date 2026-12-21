from time import perf_counter
from src.training.class_weights import batch_mass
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
        use_amp: bool = False,
        progress=None
) -> tuple[float, dict]:

    model.eval()

    metrics = SegmentationMetrics(
        num_classes=num_classes,
        device=device
    )

    last_update = 0.0
    processed = 0
    total_loss = 0.0
    total_mass = 0.0
    weights = getattr(loss_function, "weight", None)
    if weights is not None:
        weights = weights.detach().cpu().double()

    for batch_index, (images, masks) in enumerate(data_loader, 1):

        loss = validation_step(
            model=model,
            images=images,
            masks=masks,
            loss_function=loss_function,
            device=device,
            metrics=metrics,
            use_amp=use_amp
        )

        mass = batch_mass(masks, weights)

        total_loss += loss * mass
        total_mass += mass
        if progress is not None:
            processed += images.size(0)
            now = perf_counter()
            if now - last_update >= 0.2 or batch_index == len(data_loader):
                progress(batch_index, processed, total_loss / total_mass)
                last_update = now

    average_loss = total_loss / total_mass

    results = metrics.compute()

    return average_loss, results