import logging
from src.logging_config import logged_job
from src.preprocessing.dataset_splitter import check_manifest
from pathlib import Path
from time import perf_counter
from datetime import datetime
import math
import random
import shutil
import numpy as np
from src.config import CONFIG_PATH, load_config
from src.preprocessing.dataset_cache import get_cache_fingerprint
import torch
from torch import nn
from src.data.label_manager import LabelManager
from src.data.metadata import load_manifest
from src.training.data_loader import build_dataloaders
from src.training.trainer import train_epoch
from src.training.class_weights import training_weights
from src.models.factory import build_model
from src.preprocessing.dataset_cache import build_dataset_cache
from src.training.validator import validate_epoch
from src.training.visualization import save_predictions

from src.training.checkpoint import (
    save_checkpoint,
    load_checkpoint
)

from src.training.training_history import TrainingHistory

logger = logging.getLogger("segmentation.train")

def seed_all(seed):
    seed %= 2**32
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main(report=None, stop=None, log_handler=None):

    # Training Configuration

    config = load_config()["training"]
    project_root = Path(__file__).resolve().parent
    runs = project_root / "outputs" / "runs"
    resume = config["resume_run"]
    run = runs / (resume or datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    if resume and not run.is_dir():
        raise FileNotFoundError(run)
    if not resume:
        run.mkdir(parents=True)
    if report is not None:
        report(phase="Preprocessing", model=config["model"], total=config["epochs"],
               run=run.name, lr=config["learning_rate"])
    with logged_job(run / "train.log", log_handler):
        return run_training(config, project_root, run, resume, report, stop)


def run_training(config, project_root, run, resume, report, stop):
    live = report is not None
    if not live:
        def report(**fields):
            pass

    seed_all(config["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    batch_size = config["batch_size"]
    image_size = tuple(config["image_size"])
    num_workers = config["num_workers"]
    epochs = config["epochs"]
    learning_rate = config["learning_rate"]
    use_amp = config["use_amp"]

    # Dataset Paths

    dataset_root = project_root / "DroneImageDataset"

    manifest_path = project_root / "metadata/manifest.csv"

    csv_path = (
        dataset_root /
        "Dataset/training_set/gt/semantic/class_dict.csv"
    )

    # Dataset Preparation

    label_manager = LabelManager(csv_path)

    samples = load_manifest(manifest_path, dataset_root)
    check_manifest(samples)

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

    logger.info(f"Cache Preparation Time: {cache_time:.4f}s")

    # Device Selection

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # DataLoader

    train_loader, val_loader = build_dataloaders(
        samples=cached_samples,
        batch_size=batch_size,
        num_workers=num_workers,
        augment=config["augmentation"]
    )

    # Model -> src/models

    model = build_model(
        config["model"],
        num_classes=label_manager.num_classes
    ).to(device)

    # Loss Function

    weights = training_weights(
        cached_samples["train"], label_manager.num_classes, config["class_weight_cap"]
    )
    for label in label_manager.labels:
        logger.debug(f"{label.name}: {weights[label.class_id].item():.4f}")
    loss_function = nn.CrossEntropyLoss(weight=weights.to(device))

    report(labels=[label.name for label in label_manager.labels],
           weights=weights.tolist(), device=device.type)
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

    logger.info("TRAINING CONFIGURATION")
    logger.info("Model: %s", config["model"])

    logger.info(f"Device: {device}")

    if device.type == "cuda":
        logger.info(f"GPU: {torch.cuda.get_device_name(device)}")

    logger.info(f"AMP Enabled: {scaler.is_enabled()}")
    logger.info(f"Classes: {label_manager.num_classes}")
    logger.info(f"Train samples: {len(train_loader.dataset)}")
    logger.info(f"Validation samples: {len(val_loader.dataset)}")
    logger.info(f"Train batches: {len(train_loader)}")
    logger.info(f"Validation batches: {len(val_loader)}")
    logger.info(f"Batch size: {batch_size}")
    logger.info(f"Image size: {image_size}")
    logger.info(f"Workers: {num_workers}")
    logger.info(f"Epochs: {epochs}")
    logger.info(f"Learning rate: {learning_rate}")

    logger.info(
        f"Model parameters: "
        f"{sum(p.numel() for p in model.parameters())}"
    )


    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=config["lr_factor"],
        patience=config["lr_patience"], threshold=0.0,
        min_lr=config["min_lr"], cooldown=config["lr_cooldown"]
    )
    checkpoint_dir = run / "checkpoints"
    history_dir = run / "history"
    history = TrainingHistory()
    best_miou = float("-inf")
    best_epoch = None
    start = 0
    fingerprint = get_cache_fingerprint(samples, label_manager.color_to_id, image_size)
    if resume:
        previous = load_config(run / "config.yml")["training"]
        for key in config:
            if key not in {"resume_run", "epochs", "early_stop_patience", "prediction_samples"}:
                if previous[key] != config[key]:
                    raise ValueError(f"Changed setting on resume: {key}")
        state = load_checkpoint(checkpoint_dir / "last.pt", model, device, optimizer, scaler)
        if state["fingerprint"] != fingerprint:
            raise ValueError("Dataset changed since checkpoint")
        scheduler.load_state_dict(state["scheduler"])
        history.records = state["records"]
        start = state["epoch"]
        logger.info("Resuming after epoch %d", start)
        best_epoch = state["best_epoch"]
        best_miou = state["best_miou"]
        if epochs <= start:
            raise ValueError(f"Set epochs above {start} to resume")
        shutil.copyfile(CONFIG_PATH, run / f"resume_{start}.yml")
    else:
        shutil.copyfile(CONFIG_PATH, run / "config.yml")
        shutil.copyfile(manifest_path, run / "manifest.csv")
        shutil.copyfile(csv_path, run / "class_dict.csv")
    logger.info(f"Run: {run}")

    report(history=list(history.records), start=start, epoch=start,
           best=best_miou, best_epoch=best_epoch,
           ious=state["val_metrics"]["class_iou"] if resume else None,
           train_batches=len(train_loader), val_batches=len(val_loader))
    stopped = False
    for epoch in range(start, epochs):
        if stop is not None and stop.is_set():
            logger.info("Stopped before epoch %d", epoch + 1)
            if not start and epoch == 0:
                return "Stopped"
            stopped = True
            break
        # Recreate worker seeds and sampling order at every epoch boundary.
        seed_all(config["seed"] + epoch)
        train_loader.sampler.set_epoch(config["seed"] + epoch)
        lr = optimizer.param_groups[0]["lr"]
        logger.info(f"Learning rate: {lr}")
        logger.info(f"Starting Epoch [{epoch + 1}/{epochs}]")

        # Training

        report(phase="Training", epoch=epoch + 1, batch=0, lr=lr,
               batches=len(train_loader), speed=None, live_speed=None)
        epoch_start = perf_counter()

        previous_time = None
        previous_seen = 0
        live_speed = None

        def training_progress(batch, seen, average):
            nonlocal previous_time, previous_seen, live_speed
            now = perf_counter()
            if previous_time is None or now - previous_time >= 0.15:
                if previous_time is not None:
                    live_speed = (seen - previous_seen) / (now - previous_time)
                previous_time, previous_seen = now, seen
            report(batch=batch, train_loss=average, live_speed=live_speed,
                   speed=seen / max(now - epoch_start, 1e-6))

        train_loss = train_epoch(
            model=model,
            data_loader=train_loader,
            loss_function=loss_function,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
            progress=training_progress if live else None
        )

        if device.type == "cuda":
            torch.cuda.synchronize()

        epoch_time = perf_counter() - epoch_start


        images_per_second = (
                len(train_loader.dataset) / epoch_time
        )

        # Validation

        report(phase="Validation", batch=0, batches=len(val_loader),
               train_loss=train_loss, train_time=epoch_time, speed=images_per_second)
        validation_start = perf_counter()

        val_loss, val_metrics = validate_epoch(
            model=model,
            data_loader=val_loader,
            loss_function=loss_function,
            device=device,
            num_classes=label_manager.num_classes,
            use_amp=use_amp,
            progress=(lambda batch, seen, avg: report(batch=batch, val_loss=avg))
            if live else None
        )

        if device.type == "cuda":
            torch.cuda.synchronize()

        validation_time = (
                perf_counter() - validation_start
        )

        history.update(
            learning_rate=lr,
            epoch=epoch + 1,
            train_loss=train_loss,
            val_loss=val_loss,
            val_metrics=val_metrics,
            train_time=epoch_time,
            validation_time=validation_time
        )

        # Logging


        logger.info(
            f"Epoch [{epoch + 1}/{epochs}] | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f}"
        )

        logger.info(f"Train Time: {epoch_time:.2f}s")
        logger.info(f"Validation Time: {validation_time:.2f}s")
        logger.info(f"Throughput: {images_per_second:.2f} images/s")

        logger.info(
            f"Pixel Accuracy: "
            f"{val_metrics['pixel_accuracy']:.2%}"
        )

        logger.info(
            f"Mean IoU: "
            f"{val_metrics['mean_iou']:.2%}"
        )


        if logger.isEnabledFor(logging.DEBUG):

            logger.debug("PER CLASS IoU")

            for class_id, iou in enumerate(
                    val_metrics["class_iou"]
            ):
                logger.debug(f"Class {class_id:02d} {label_manager.labels[class_id].name}: {iou:.2%}")
        current_miou = val_metrics["mean_iou"]

        if not math.isfinite(current_miou):
            raise ValueError("Non-finite validation mIoU")
        scheduler.step(current_miou)
        next_lr = optimizer.param_groups[0]["lr"]
        if next_lr != lr:
            logger.info("Learning rate reduced from %g to %g", lr, next_lr)
        improved = current_miou > best_miou
        if improved:
            best_epoch, best_miou = epoch + 1, current_miou
            logger.info("New best mIoU: %.2f%%", best_miou * 100)

        report(phase="Checkpointing", record=history.records[-1].copy(),
               ious=val_metrics["class_iou"], best=best_miou, best_epoch=best_epoch)
        for name in (["best", "last"] if improved else ["last"]):
            save_checkpoint(
                path=checkpoint_dir / f"{name}.pt", model=model,
                optimizer=optimizer, scaler=scaler, epoch=epoch + 1,
                train_loss=train_loss, val_loss=val_loss, val_metrics=val_metrics,
                best_miou=best_miou, best_epoch=best_epoch,
                scheduler=scheduler.state_dict(), records=history.records,
                class_weights=weights.tolist(),
                model_name=config["model"], fingerprint=fingerprint
            )
            logger.debug("Checkpoint saved: %s.pt", name)
        history.save_csv(history_dir / "history.csv")
        if stop is not None and stop.is_set() and epoch + 1 < epochs:
            logger.info("Stopped after saving epoch %d", epoch + 1)
            stopped = True
            break
        patience = config["early_stop_patience"]
        if patience and epoch + 1 - best_epoch >= patience:
            logger.info(f"Early stopping at epoch {epoch + 1}")
            break

    report(phase="Finalizing")
    history.plot(
        output_dir=history_dir
    )

    if best_epoch is None:
        raise RuntimeError("No valid best checkpoint")

    logger.info(f"Best Epoch: {best_epoch}")
    logger.info(f"Best mIoU: {best_miou:.2%}")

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
        output_dir=run / "predictions",
        num_samples=config["prediction_samples"],
        use_amp=use_amp
    )

    return "Stopped" if stopped else "Completed"


if __name__ == "__main__":
    import argparse
    import matplotlib
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true", help="Train without Qt")
    if parser.parse_args().headless:
        main()
    else:
        from src.ui.dashboard import launch
        raise SystemExit(launch(main))