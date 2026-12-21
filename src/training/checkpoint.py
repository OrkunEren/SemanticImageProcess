from pathlib import Path

import torch

from torch import nn
from torch.optim import Optimizer
from torch.amp import GradScaler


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
        **state
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint = {
        **state,
        "epoch": epoch,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "scaler_state_dict": scaler.state_dict(),

        "train_loss": train_loss,

        "val_loss": val_loss,

        "val_metrics": val_metrics,

        "best_miou": best_miou
    }

    tmp = path.with_suffix(".tmp")
    torch.save(checkpoint, tmp)
    tmp.replace(path)


def load_checkpoint(
        path: Path,
        model: nn.Module,
        device: torch.device,
        optimizer: Optimizer | None = None,
        scaler: GradScaler | None = None
) -> dict:

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=True
    )

    saved_model = checkpoint.get("model_name")
    if saved_model and saved_model != type(model).__name__:
        raise ValueError(f"Checkpoint contains {saved_model}, requested {type(model).__name__}")

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    if optimizer is not None:

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

    if scaler is not None and scaler.is_enabled():

        scaler_state = checkpoint["scaler_state_dict"]

        if scaler_state:
            scaler.load_state_dict(scaler_state)

    return checkpoint