from time import perf_counter
import logging
from src.training.class_weights import batch_mass
import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from torch.amp import GradScaler

logger = logging.getLogger("segmentation.trainer")


def train_step(
        model: nn.Module,
        images: torch.Tensor,
        masks: torch.Tensor,
        loss_function: nn.Module,
        optimizer: Optimizer,
        device: torch.device,
        scaler: GradScaler
) -> float:

    images = images.to(device, non_blocking=True)
    masks = masks.to(device, non_blocking=True)

    optimizer.zero_grad(set_to_none=True)

    with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=scaler.is_enabled()
    ):
        predictions = model(images)
        loss = loss_function(predictions, masks)

    scaler.scale(loss).backward()

    scaler.step(optimizer)

    scaler.update()

    return loss.item()


def train_epoch(
        model: nn.Module,
        data_loader: DataLoader,
        loss_function: nn.Module,
        optimizer: Optimizer,
        device: torch.device,
        scaler: GradScaler,
        progress=None
) -> float:

    model.train()

    last_update = 0.0
    processed = 0
    total_loss = 0.0
    total_mass = 0.0
    weights = getattr(loss_function, "weight", None)
    if weights is not None:
        weights = weights.detach().cpu().double()

    for batch_index, (images, masks) in enumerate(
            data_loader,
            start=1
    ):

        loss = train_step(
            model=model,
            images=images,
            masks=masks,
            loss_function=loss_function,
            optimizer=optimizer,
            device=device,
            scaler=scaler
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

        if batch_index % 10 == 0:
            logger.debug(
                f"Batch [{batch_index}/{len(data_loader)}] | "
                f"Loss: {loss:.4f} | "
                f"Average Loss: "
                f"{total_loss / total_mass:.4f}"
            )

    return total_loss / total_mass