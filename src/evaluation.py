"""Validation metrics, training history and qualitative segmentation output."""
import csv
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchmetrics.classification import MulticlassConfusionMatrix, MulticlassJaccardIndex

from .data_io import IGNORE_INDEX
from .dataset import batch_mass

logger = logging.getLogger("segmentation.visualization")


class GroupedCrossEntropy(nn.Module):
    """For a coarse label, supervise the summed probability of its compatible classes."""

    def __init__(self, weight: torch.Tensor, groups: dict[int, tuple[int, ...]]):
        super().__init__()
        self.register_buffer("weight", weight)
        width = 1 + max(map(len, groups.values()), default=0)
        members = torch.full((len(weight), width), -1, dtype=torch.long)
        members[:, 0] = torch.arange(len(weight))
        for parent, children in groups.items():
            ids = (parent, *children)
            if len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= len(weight):
                raise ValueError(f"Invalid class group: {ids}")
            members[parent, :len(ids)] = torch.tensor(ids)
        self.register_buffer("members", members.to(weight.device))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ignored = targets == IGNORE_INDEX
        safe = targets.masked_fill(ignored, 0).long()
        # Gather only the few compatible scores per pixel. No one-hot target tensor.
        ids = self.members[safe].movedim(-1, 1)
        dtype = torch.float32 if logits.dtype in (torch.float16, torch.bfloat16) else logits.dtype
        log_probs = logits.log_softmax(dim=1, dtype=dtype)
        selected = log_probs.gather(1, ids.clamp_min(0)).masked_fill(ids < 0, -torch.inf)
        nll = -torch.logsumexp(selected, dim=1)
        # Same denominator as batch_mass, kept on-device even for a fully ignored batch.
        mass = self.weight[safe].to(dtype).masked_fill(ignored, 0)
        return (nll * mass).sum() / mass.sum().clamp_min(torch.finfo(dtype).tiny)

    def metric_predictions(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Credit a child only at pixels annotated with its broader parent."""
        ignored = targets == IGNORE_INDEX
        ids = self.members[targets.masked_fill(ignored, 0).long()]
        matches = (ids == predictions.unsqueeze(-1)).any(dim=-1)
        return torch.where(matches & ~ignored, targets, predictions)


class SegmentationMetrics:
    def __init__(self, num_classes: int, device: torch.device):
        self._iou = MulticlassJaccardIndex(
            num_classes=num_classes, average=None, ignore_index=IGNORE_INDEX
        ).to(device)
        self._confusion_matrix = MulticlassConfusionMatrix(
            num_classes=num_classes, ignore_index=IGNORE_INDEX
        ).to(device)

    def reset(self) -> None:
        self._iou.reset()
        self._confusion_matrix.reset()

    @torch.no_grad()
    def update(self, predictions: torch.Tensor, targets: torch.Tensor) -> None:
        self._iou.update(predictions, targets)
        self._confusion_matrix.update(predictions, targets)

    def compute(self) -> dict:
        matrix = self._confusion_matrix.compute()
        # Retain classes predicted in error even if absent from the true mask.
        valid_classes = (matrix.sum(dim=0) + matrix.sum(dim=1)) > 0
        class_iou = self._iou.compute().masked_fill(~valid_classes, float("nan"))
        return {
            "pixel_accuracy": (matrix.diag().sum() / matrix.sum()).item(),
            "mean_iou": torch.nanmean(class_iou).item(),
            "class_iou": class_iou.cpu().tolist(),
        }


def validation_step(
    model: nn.Module,
    images: torch.Tensor,
    masks: torch.Tensor,
    loss_function: nn.Module,
    device: torch.device,
    metrics: SegmentationMetrics,
    use_amp: bool = False,
) -> float:
    images = images.to(device, non_blocking=True)
    masks = masks.to(device, non_blocking=True)
    with torch.autocast(
        device_type=device.type, dtype=torch.float16, enabled=use_amp and device.type == "cuda"
    ):
        predictions = model(images)
        loss = loss_function(predictions, masks)
    classes = predictions.argmax(dim=1)
    if isinstance(loss_function, GroupedCrossEntropy):
        classes = loss_function.metric_predictions(classes, masks)
    metrics.update(classes, masks)
    return loss.item()


@torch.inference_mode()
def validate_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
    num_classes: int,
    use_amp: bool = False,
    progress=None,
) -> tuple[float, dict]:
    model.eval()
    metrics = SegmentationMetrics(num_classes, device)
    last_update = 0.0
    processed = 0
    total_loss = total_mass = 0.0
    weights = getattr(loss_function, "weight", None)
    if weights is not None:
        weights = weights.detach().cpu().double()

    for batch_index, (images, masks) in enumerate(data_loader, 1):
        mass = batch_mass(masks, weights)
        if mass:
            loss = validation_step(model, images, masks, loss_function, device, metrics, use_amp)
            total_loss += loss * mass
            total_mass += mass
        if progress is not None and total_mass:
            processed += images.size(0)
            now = perf_counter()
            if now - last_update >= 0.2 or batch_index == len(data_loader):
                progress(batch_index, processed, total_loss / total_mass)
                last_update = now

    if not total_mass:
        raise ValueError("No labeled validation pixels")
    return total_loss / total_mass, metrics.compute()


class TrainingHistory:
    def __init__(self):
        self.records: list[dict] = []

    def update(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        val_metrics: dict,
        train_time: float,
        learning_rate: float,
        validation_time: float,
    ) -> None:
        self.records.append({
            "epoch": epoch,
            "learning_rate": learning_rate,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "pixel_accuracy": val_metrics["pixel_accuracy"],
            "mean_iou": val_metrics["mean_iou"],
            "train_time": train_time,
            "validation_time": validation_time,
        })

    def save_csv(self, path: Path) -> None:
        if not self.records:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(self.records[0]))
            writer.writeheader()
            writer.writerows(self.records)

    def plot(self, output_dir: Path) -> None:
        if not self.records:
            return
        import matplotlib.pyplot as plt

        output_dir.mkdir(parents=True, exist_ok=True)
        epochs = [record["epoch"] for record in self.records]
        for filename, title, ylabel, series, scale in (
            ("loss.png", "Training and Validation Loss", "Loss",
             {"train_loss": "Train Loss", "val_loss": "Validation Loss"}, 1),
            ("metrics.png", "Segmentation Metrics", "Percentage (%)",
             {"pixel_accuracy": "Pixel Accuracy", "mean_iou": "Mean IoU"}, 100),
        ):
            fig, ax = plt.subplots(figsize=(10, 6))
            for field, label in series.items():
                ax.plot(epochs, [r[field] * scale for r in self.records], label=label)
            ax.set(xlabel="Epoch", ylabel=ylabel, title=title)
            if scale == 100:
                ax.set_ylim(0, 100)
            ax.legend()
            ax.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(output_dir / filename, dpi=150)
            plt.close(fig)


def build_palette(color_to_id: dict) -> np.ndarray:
    palette = np.zeros((len(color_to_id), 3), dtype=np.uint8)
    for color, class_id in color_to_id.items():
        palette[class_id] = color
    return palette


def colorize_mask(class_mask: np.ndarray, palette: np.ndarray) -> np.ndarray:
    colored = np.zeros((*class_mask.shape, 3), dtype=np.uint8)
    valid = class_mask != IGNORE_INDEX
    colored[valid] = palette[class_mask[valid]]
    return colored


def tensor_to_image(image: torch.Tensor) -> np.ndarray:
    return image.detach().cpu().permute(1, 2, 0).numpy()


def save_comparison(
    image: np.ndarray, ground_truth: np.ndarray, prediction: np.ndarray, output_path: Path
) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(18, 6))
    images = (image, ground_truth, prediction)
    titles = ("Original Image", "Ground Truth", "Prediction")
    for ax, img, title in zip(axes, images, titles):
        ax.imshow(img, interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


@torch.inference_mode()
def save_predictions(
    model: nn.Module,
    dataset: Dataset,
    color_to_id: dict,
    device: torch.device,
    output_dir: Path,
    num_samples: int = 5,
    use_amp: bool = False,
) -> None:
    model.eval()
    output_dir.mkdir(parents=True, exist_ok=True)
    palette = build_palette(color_to_id)
    for index in range(min(num_samples, len(dataset))):
        image, mask = dataset[index]
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=use_amp and device.type == "cuda"
        ):
            logits = model(image.unsqueeze(0).to(device))
        prediction = logits.argmax(dim=1).squeeze(0).cpu().numpy()
        output_path = output_dir / f"sample_{index:03d}.png"
        save_comparison(
            tensor_to_image(image),
            colorize_mask(mask.cpu().numpy(), palette),
            colorize_mask(prediction, palette),
            output_path,
        )
        logger.debug("Prediction saved: %s", output_path)
