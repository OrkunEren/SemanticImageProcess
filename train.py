"""Train or resume a segmentation model with the dashboard or --headless."""
import logging
import hashlib
import math
import random
import shutil
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.amp import GradScaler
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from src.config import CONFIG_PATH, load_config, logged_job, validate_resume_config
from src.data_io import (
    GLOBAL_CSV, IGNORE_INDEX, external_manifest_path, global_labels, load_training_samples,
)
from src.dataset import (
    batch_mass, build_dataloaders, build_dataset_cache, get_cache_fingerprint, training_weights,
    build_global_dataloaders,
)
from src.evaluation import GroupedCrossEntropy, TrainingHistory, save_predictions, validate_epoch
from src.label_pool import OUTPUT as GLOBAL_DATA, POOL_FILE, load_global, training_scenes
from src.model import build_model, initialize_from_checkpoint, load_checkpoint, save_checkpoint

logger = logging.getLogger("segmentation.train")
batch_logger = logging.getLogger("segmentation.trainer")


def seed_all(seed: int) -> None:
    seed %= 2**32
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_step(
    model: nn.Module,
    images: torch.Tensor,
    masks: torch.Tensor,
    loss_function: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
    scaler: GradScaler,
) -> float:
    images = images.to(device, non_blocking=True)
    masks = masks.to(device, non_blocking=True)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
        loss = loss_function(model(images), masks)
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
    progress=None,
) -> float:
    model.train()
    last_update = 0.0
    processed = 0
    total_loss = total_mass = 0.0
    weights = getattr(loss_function, "weight", None)
    if weights is not None:
        weights = weights.detach().cpu().double()

    for batch_index, (images, masks) in enumerate(data_loader, 1):
        # CrossEntropyLoss(mean) would be undefined for an all-ignored crop.
        mass = batch_mass(masks, weights)
        if mass:
            loss = train_step(model, images, masks, loss_function, optimizer, device, scaler)
            total_loss += loss * mass
            total_mass += mass
            if batch_index % 10 == 0:
                batch_logger.debug(
                    "Batch [%d/%d] | Loss: %.4f | Average Loss: %.4f",
                    batch_index, len(data_loader), loss, total_loss / total_mass,
                )
        if progress is not None and total_mass:
            processed += images.size(0)
            now = perf_counter()
            if now - last_update >= 0.2 or batch_index == len(data_loader):
                progress(batch_index, processed, total_loss / total_mass)
                last_update = now

    if not total_mass:
        raise ValueError("No labeled training pixels")
    return total_loss / total_mass


def _prepare_data(project_root, full_config, labels, global_samples=None):
    config = full_config["training"]
    patch_mode = config["input_mode"] == "patch"
    image_size = tuple(config["patch_size" if patch_mode else "image_size"])
    if config["dataset_mode"] == "global":
        # Only the fixed training and validation splits enter the loader and its fingerprint.
        selected = {s: global_samples[s] for s in ("train", "validation")}
        key = get_cache_fingerprint(selected, labels.color_to_id, image_size, patch_mode)
        schema = (project_root / GLOBAL_DATA / POOL_FILE).read_bytes()
        fingerprint = hashlib.sha256(key.encode() + schema).hexdigest()
        logger.info("Global sources: %d train, %d validation. On-demand image decoding.",
                    len(selected["train"]), len(selected["validation"]))
        # The converter writes all void pixels as 255. Global ID 0 is paved-area.
        scenes = training_scenes(project_root) if config["patch_sampling"] else None
        priority = tuple(labels.name_to_id[k] for k in ("person", "vehicle"))
        loaders = build_global_dataloaders(selected, config, labels.num_classes,
                                           scenes=scenes, priority=priority)
        return (*loaders, fingerprint)
    samples = load_training_samples(project_root, full_config, labels)
    colors = labels.color_to_id

    cache_start = perf_counter()
    cached = build_dataset_cache(
        samples=samples, color_to_id=colors, cache_root=project_root / "dataset_cache",
        image_size=image_size, patch_mode=patch_mode,
    )
    logger.info("Cache Preparation Time: %.4fs", perf_counter() - cache_start)
    train_loader, val_loader = build_dataloaders(
        samples=cached, batch_size=config["batch_size"], num_workers=config["num_workers"],
        augment=config["augmentation"], native_patches=patch_mode,
    )
    weights = training_weights(cached["train"], labels.num_classes, config["class_weight_cap"])
    fingerprint = get_cache_fingerprint(samples, colors, image_size, patch_mode)
    return train_loader, val_loader, weights, fingerprint


def _snapshot_inputs(project_root, run, full_config):
    shutil.copyfile(CONFIG_PATH, run / "config.yml")
    if full_config["training"]["dataset_mode"] == "global":
        for name in ("manifest.csv", GLOBAL_CSV, POOL_FILE, "summary.json"):
            shutil.copyfile(project_root / GLOBAL_DATA / name, run / name)
        return
    shutil.copyfile(project_root / "metadata/manifest.csv", run / "manifest.csv")
    shutil.copyfile(project_root / GLOBAL_CSV, run / GLOBAL_CSV)
    if full_config["huggingface"]["enabled"]:
        shutil.copyfile(
            external_manifest_path(project_root, full_config), run / "external_manifest.csv"
        )


def _resume(run, previous, config, fingerprint, model, device, optimizer, scaler, scheduler):
    state = load_checkpoint(run / "checkpoints/last.pt", model, device, optimizer, scaler)
    if state["fingerprint"] != fingerprint:
        raise ValueError("Dataset changed since checkpoint")
    start = state["epoch"]
    if config["epochs"] <= start:
        raise ValueError(f"Set epochs above {start} to resume")

    scheduler.load_state_dict(state["scheduler"])
    logger.info("Resuming after epoch %d", start)
    # Older checkpoints recorded the batch size only in the run configuration.
    last_batch = state.get("batch_size", previous["batch_size"])
    last_amp = state.get("use_amp", bool(state.get("scaler_state_dict")))
    if (last_batch, last_amp) != (config["batch_size"], scaler.is_enabled()):
        logger.warning(
            "Training settings changed after epoch %d: batch_size %d -> %d, AMP %s -> %s. "
            "The training trajectory may change.",
            start, last_batch, config["batch_size"], last_amp, scaler.is_enabled(),
        )
    shutil.copyfile(CONFIG_PATH, run / f"resume_{start}.yml")
    return state


def _log_configuration(config, device, labels, model, scaler, train_loader, val_loader):
    logger.info("TRAINING CONFIGURATION")
    logger.info("Model: %s", config["model"])
    if config["model"] == "UNet":
        logger.info("Base channels: %d", config["base_channels"])
    if config["use_amp"] and not scaler.is_enabled():
        logger.warning("AMP requested but CUDA is unavailable. Using FP32.")
    logger.info("Device: %s", device)
    if device.type == "cuda":
        logger.info("GPU: %s", torch.cuda.get_device_name(device))
    logger.info("AMP Enabled: %s", scaler.is_enabled())
    logger.info("Classes: %d", labels.num_classes)
    logger.info("Train samples per epoch: %d of %d", len(train_loader.sampler), len(train_loader.dataset))
    if config.get("patch_sampling"):
        logger.info("Patch sampling enabled. Two complementary epochs cover the full patch pool.")
    logger.info("Validation samples: %d", len(val_loader.dataset))
    logger.info("Train batches: %d", len(train_loader))
    logger.info("Validation batches: %d", len(val_loader))
    logger.info("Batch size: %d", config["batch_size"])
    size = "patch_size" if config["input_mode"] == "patch" else "image_size"
    logger.info("Input mode: %s, size: %s", config["input_mode"], tuple(config[size]))
    logger.info("Workers: %d", config["num_workers"])
    logger.info("Epochs: %d", config["epochs"])
    logger.info("Learning rate: %s", config["learning_rate"])
    logger.info("Model parameters: %d", sum(p.numel() for p in model.parameters()))


def _log_epoch(record, epochs, speed, labels, metrics):
    logger.info(
        "Epoch [%d/%d] | Train Loss: %.6f | Val Loss: %.6f",
        record["epoch"], epochs, record["train_loss"], record["val_loss"],
    )
    logger.info("Train Time: %.2fs", record["train_time"])
    logger.info("Validation Time: %.2fs", record["validation_time"])
    logger.info("Throughput: %.2f images/s", speed)
    logger.info("Pixel Accuracy: %.2f%%", record["pixel_accuracy"] * 100)
    logger.info("Mean IoU: %.2f%%", record["mean_iou"] * 100)
    logger.debug("PER CLASS IoU")
    for label, iou in zip(labels.labels, metrics["class_iou"]):
        logger.debug("Class %02d %s: %.2f%%", label.class_id, label.name, iou * 100)


def _run_epoch(
    epoch, config, model, device, train_loader, val_loader, labels,
    optimizer, scaler, loss_function, history, report,
):
    """Run both phases; a user stop request is handled only after checkpointing."""
    seed = config["seed"] + epoch - 1
    seed_all(seed)
    train_loader.sampler.set_epoch(seed)
    lr = optimizer.param_groups[0]["lr"]
    logger.info("Learning rate: %s", lr)
    logger.info("Starting Epoch [%d/%d]", epoch, config["epochs"])
    if report:
        report(
            phase="Training", epoch=epoch, batch=0, lr=lr, batches=len(train_loader),
            train_batches=len(train_loader), speed=None, live_speed=None,
        )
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
        model, train_loader, loss_function, optimizer, device, scaler,
        progress=training_progress if report else None,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_time = perf_counter() - epoch_start
    speed = len(train_loader.sampler) / train_time

    if report:
        report(phase="Validation", batch=0, batches=len(val_loader),
               train_loss=train_loss, train_time=train_time, speed=speed)
    validation_start = perf_counter()
    val_loss, metrics = validate_epoch(
        model, val_loader, loss_function, device, labels.num_classes, config["use_amp"],
        progress=(lambda batch, seen, avg: report(batch=batch, val_loss=avg)) if report else None,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    validation_time = perf_counter() - validation_start
    if not math.isfinite(metrics["mean_iou"]):
        raise ValueError("Non-finite validation mIoU")

    history.update(epoch, train_loss, val_loss, metrics, train_time, lr, validation_time)
    _log_epoch(history.records[-1], config["epochs"], speed, labels, metrics)
    return metrics


def run_training(full_config, project_root, run, previous, report, stop):
    config = full_config["training"]
    seed_all(config["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    samples, groups = None, {}
    if config["dataset_mode"] == "global":
        labels, samples, groups = load_global(project_root)
    else:
        labels = global_labels(project_root)
    if previous is not None:
        labels.check_snapshot(run)
    model = build_model(config["model"], labels.num_classes, config["base_channels"])
    if config.get("init_checkpoint"):
        # New optimizer, scheduler and history. Only model parameters carry over.
        path = project_root / config["init_checkpoint"]
        initialize_from_checkpoint(path, model, labels)
        logger.info("Initialized model weights from %s", path)

    train_loader, val_loader, weights, fingerprint = _prepare_data(project_root, full_config, labels, samples)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    for label in labels.labels:
        logger.debug("%s: %.4f", label.name, weights[label.class_id].item())
    if report:
        report(labels=[label.name for label in labels.labels], weights=weights.tolist(),
               device=device.type)
    if groups:
        logger.info("Coarse-label supervision and hierarchy-aware validation enabled")
        loss_function = GroupedCrossEntropy(weights.to(device), groups)
    else:
        loss_function = nn.CrossEntropyLoss(weight=weights.to(device), ignore_index=IGNORE_INDEX)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    scaler = GradScaler("cuda", enabled=config["use_amp"] and device.type == "cuda")
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=config["lr_factor"], patience=config["lr_patience"],
        threshold=0.0, min_lr=config["min_lr"], cooldown=config["lr_cooldown"],
    )
    _log_configuration(config, device, labels, model, scaler, train_loader, val_loader)
    history = TrainingHistory()
    start = 0
    best_miou, best_epoch, ious = float("-inf"), None, None
    if previous is not None:
        state = _resume(run, previous, config, fingerprint, model, device, optimizer, scaler, scheduler)
        start = state["epoch"]
        history.records = state["records"]
        best_miou, best_epoch = state["best_miou"], state["best_epoch"]
        ious = state["val_metrics"]["class_iou"]
        del state
    else:
        _snapshot_inputs(project_root, run, full_config)
    logger.info("Run: %s", run)
    if report:
        report(history=list(history.records), start=start, epoch=start, best=best_miou,
               best_epoch=best_epoch, ious=ious, train_batches=len(train_loader),
               val_batches=len(val_loader))

    stopped = False
    epochs = config["epochs"]
    for epoch in range(start + 1, epochs + 1):
        if stop is not None and stop.is_set():
            logger.info("Stopped before epoch %d", epoch)
            if epoch == 1:
                return "Stopped"
            stopped = True
            break

        metrics = _run_epoch(
            epoch, config, model, device, train_loader, val_loader, labels,
            optimizer, scaler, loss_function, history, report,
        )
        score = metrics["mean_iou"]
        record = history.records[-1]
        scheduler.step(score)
        next_lr = optimizer.param_groups[0]["lr"]
        if next_lr != record["learning_rate"]:
            logger.info("Learning rate reduced from %g to %g", record["learning_rate"], next_lr)
        improved = score > best_miou
        if improved:
            best_epoch, best_miou = epoch, score
            logger.info("New best mIoU: %.2f%%", best_miou * 100)
        if report:
            report(phase="Checkpointing", record=record.copy(), ious=metrics["class_iou"],
                   best=best_miou, best_epoch=best_epoch)

        for name in (("best", "last") if improved else ("last",)):
            save_checkpoint(
                path=run / "checkpoints" / f"{name}.pt", model=model,
                optimizer=optimizer, scaler=scaler, epoch=epoch,
                train_loss=record["train_loss"], val_loss=record["val_loss"], val_metrics=metrics,
                best_miou=best_miou, best_epoch=best_epoch, scheduler=scheduler.state_dict(),
                records=history.records, class_weights=weights.tolist(), batch_size=config["batch_size"],
                use_amp=scaler.is_enabled(), model_name=config["model"], fingerprint=fingerprint,
            )
            logger.debug("Checkpoint saved: %s.pt", name)
        history.save_csv(run / "history/history.csv")
        if stop is not None and stop.is_set() and epoch < epochs:
            logger.info("Stopped after saving epoch %d", epoch)
            stopped = True
            break
        patience = config["early_stop_patience"]
        if patience and epoch - best_epoch >= patience:
            logger.info("Early stopping at epoch %d", epoch)
            break

    if report:
        report(phase="Finalizing")
    history.plot(run / "history")
    if best_epoch is None:
        raise RuntimeError("No valid best checkpoint")
    logger.info("Best Epoch: %d", best_epoch)
    logger.info("Best mIoU: %.2f%%", best_miou * 100)
    load_checkpoint(run / "checkpoints/best.pt", model, device)
    save_predictions(
        model, val_loader.dataset, labels.color_to_id, device, run / "predictions",
        num_samples=config["prediction_samples"], use_amp=config["use_amp"],
    )
    return "Stopped" if stopped else "Completed"


def main(report=None, stop=None, log_handler=None):
    full_config = load_config()
    config = full_config["training"]
    project_root = Path(__file__).resolve().parent
    resume = config["resume_run"]
    run = project_root / "outputs/runs" / (resume or datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    previous = None
    if resume:
        if not run.is_dir():
            raise FileNotFoundError(run)
        saved_config = load_config(run / "config.yml")
        previous = saved_config["training"]
        validate_resume_config(previous, config)
        # Reject source changes before spending time rebuilding caches.
        old_hf, new_hf = saved_config["huggingface"], full_config["huggingface"]
        if (old_hf["enabled"] or new_hf["enabled"]) and old_hf != new_hf:
            raise ValueError(
                "Hugging Face sources changed. Start a new run with resume_run: null "
                "and set init_checkpoint to the weights you want to transfer."
            )
    else:
        run.mkdir(parents=True)
    if report is not None:
        title = config["model"]
        if title == "UNet":
            title += f" {config['base_channels']}ch"
        report(phase="Preprocessing", model=title, total=config["epochs"],
               run=run.name, lr=config["learning_rate"])
    with logged_job(run / "train.log", log_handler):
        return run_training(full_config, project_root, run, previous, report, stop)


if __name__ == "__main__":
    import argparse
    import matplotlib

    matplotlib.use("Agg")
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true", help="Train without Qt")
    if parser.parse_args().headless:
        main()
    else:
        from src.dashboard import launch

        raise SystemExit(launch(main))
