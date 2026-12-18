import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from torch.amp import GradScaler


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
        scaler: GradScaler
) -> float:

    model.train()

    total_loss = 0.0
    total_samples = 0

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

        batch_size = images.size(0)

        total_loss += loss * batch_size
        total_samples += batch_size

        if batch_index % 10 == 0:
            print(
                f"Batch [{batch_index}/{len(data_loader)}] | "
                f"Loss: {loss:.4f} | "
                f"Average Loss: "
                f"{total_loss / total_samples:.4f}"
            )

    return total_loss / total_samples