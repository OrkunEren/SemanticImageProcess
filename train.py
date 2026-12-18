from pathlib import Path
from time import perf_counter
import torch
from torch import nn
from src.data.label_manager import LabelManager
from src.data.metadata import load_manifest
from src.training.data_loader import build_dataloaders
from src.training.trainer import train_epoch
from src.models.simple_cnn import SimpleCNN
from src.preprocessing.dataset_cache import build_dataset_cache
from src.training.validator import validate_epoch
from src.training.visualization import save_predictions

from src.training.checkpoint import (
    save_checkpoint,
    load_checkpoint
)

from src.training.training_history import TrainingHistory

def main():

    # Training Configuration

    batch_size = 2
    image_size = (512, 768)
    num_workers = 4
    epochs = 30
    learning_rate = 0.001
    use_amp = False ## True when model is too complicated

    # Dataset Paths

    project_root = Path(__file__).resolve().parent
    dataset_root = project_root / "DroneImageDataset"

    manifest_path = project_root / "metadata/manifest.csv"

    csv_path = (
        dataset_root /
        "Dataset/training_set/gt/semantic/class_dict.csv"
    )

    # Dataset Preparation

    label_manager = LabelManager(csv_path)

    samples = load_manifest(manifest_path, dataset_root)

    # Dataset Cache

    cache_root = project_root / "dataset_cache"

    cache_start = perf_counter()

    cached_samples = build_dataset_cache(
        samples=samples,
        color_to_id=label_manager.color_to_id,
        cache_root=cache_root,
        image_size=image_size
    )

    cache_time = perf_counter() - cache_start

    print(f"Cache Preparation Time: {cache_time:.4f}s")

    # Device Selection

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # DataLoader

    train_loader, val_loader = build_dataloaders(
        samples=cached_samples,
        batch_size=batch_size,
        num_workers=num_workers
    )

    # Model -> src/models

    model = SimpleCNN(
        num_classes=label_manager.num_classes
    ).to(device)

    # Loss Function

    loss_function = nn.CrossEntropyLoss()

    # Optimizer

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp and device.type == "cuda"
    )

    # Training Information

    print("=" * 60)
    print("TRAINING CONFIGURATION")
    print("=" * 60)

    print(f"Device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")

    print(f"AMP Enabled: {scaler.is_enabled()}")
    print(f"Classes: {label_manager.num_classes}")
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Train batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    print(f"Batch size: {batch_size}")
    print(f"Image size: {image_size}")
    print(f"Workers: {num_workers}")
    print(f"Epochs: {epochs}")
    print(f"Learning rate: {learning_rate}")

    print(
        f"Model parameters: "
        f"{sum(p.numel() for p in model.parameters())}"
    )

    print("=" * 60)

    # Checkpoint

    checkpoint_dir = project_root / "outputs" / "checkpoints"

    best_miou = float("-inf")
    best_epoch = None

    # Training History

    history = TrainingHistory()

    # Training

    epoch_times = []

    if device.type == "cuda":
        torch.cuda.synchronize()

    training_start = perf_counter()

    for epoch in range(epochs):

        print(f"\nStarting Epoch [{epoch + 1}/{epochs}]")

        # Training

        epoch_start = perf_counter()

        train_loss = train_epoch(
            model=model,
            data_loader=train_loader,
            loss_function=loss_function,
            optimizer=optimizer,
            device=device,
            scaler=scaler
        )

        if device.type == "cuda":
            torch.cuda.synchronize()

        epoch_time = perf_counter() - epoch_start

        epoch_times.append(epoch_time)

        images_per_second = (
                len(train_loader.dataset) / epoch_time
        )

        # Validation

        validation_start = perf_counter()

        val_loss, val_metrics = validate_epoch(
            model=model,
            data_loader=val_loader,
            loss_function=loss_function,
            device=device,
            num_classes=label_manager.num_classes,
            use_amp=use_amp
        )

        if device.type == "cuda":
            torch.cuda.synchronize()

        validation_time = (
                perf_counter() - validation_start
        )

        history.update(
            epoch=epoch + 1,
            train_loss=train_loss,
            val_loss=val_loss,
            val_metrics=val_metrics,
            train_time=epoch_time,
            validation_time=validation_time
        )

        # Logging

        print("-" * 60)

        print(
            f"Epoch [{epoch + 1}/{epochs}] | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f}"
        )

        print(f"Train Time: {epoch_time:.2f}s")
        print(f"Validation Time: {validation_time:.2f}s")
        print(f"Throughput: {images_per_second:.2f} images/s")

        print(
            f"Pixel Accuracy: "
            f"{val_metrics['pixel_accuracy']:.2%}"
        )

        print(
            f"Mean IoU: "
            f"{val_metrics['mean_iou']:.2%}"
        )

        print("-" * 60)

        if epoch == epochs - 1:

            print("\nPER CLASS IoU")
            print("-" * 60)

            for class_id, iou in enumerate(
                    val_metrics["class_iou"]
            ):
                print(f"Class {class_id:02d}: {iou:.2%}")
        current_miou = val_metrics["mean_iou"]

        is_best = current_miou > best_miou

        if is_best:
            best_miou = current_miou
            best_epoch = epoch + 1

            save_checkpoint(
                path=checkpoint_dir / "best.pt",
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                epoch=epoch + 1,
                train_loss=train_loss,
                val_loss=val_loss,
                val_metrics=val_metrics,
                best_miou=best_miou
            )

            print(
                f"New Best Model | "
                f"Epoch: {best_epoch} | "
                f"mIoU: {best_miou:.2%}"
            )

        save_checkpoint(
            path=checkpoint_dir / "last.pt",
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            epoch=epoch + 1,
            train_loss=train_loss,
            val_loss=val_loss,
            val_metrics=val_metrics,
            best_miou=best_miou
        )

    history_dir = project_root / "outputs" / "history"

    history.save_csv(
        history_dir / "history.csv"
    )

    history.plot(
        output_dir=history_dir
    )

    if best_epoch is None:
        raise RuntimeError("No valid best checkpoint")

    print(f"\nBest Epoch: {best_epoch}")
    print(f"Best mIoU: {best_miou:.2%}")

    load_checkpoint(
        path=checkpoint_dir / "best.pt",
        model=model,
        device=device
    )

    save_predictions(
        model=model,
        dataset=val_loader.dataset,
        color_to_id=label_manager.color_to_id,
        device=device,
        output_dir=project_root / "outputs" / "predictions",
        num_samples=5,
        use_amp=use_amp
    )

if __name__ == "__main__":
    main()