"""Train or resume a segmentation model with the dashboard or --headless."""
import hashlib
import json
import logging
import math
import random
import shutil
from datetime import datetime
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.amp import GradScaler

from src import PROJECT_ROOT, config_dir, d10
from src.config import CONFIG_PATH, load_config, logged_job, sampling_ids, validate_resume_config
from src.data_io import (
    GLOBAL_CSV, IGNORE_INDEX, external_manifest_path, global_labels, load_training_samples,
)
from src.d16 import D16Loss, LABELS, LOSS_CONFIG, PALETTE
from src.dataset import (
    batch_mass, build_dataloaders, build_dataset_cache, get_cache_fingerprint, training_weights,
    build_global_dataloaders, b_loaders, b_dataset,
)
from src.evaluation import BPreviews, GroupedCrossEntropy, TrainingHistory, save_predictions, validate_epoch, evaluate_b
from src.label_pool import OUTPUT as GLOBAL_DATA, POOL_FILE, load_global, training_scenes
from src.model import (
    build_model, import_d16_checkpoint, initialize_from_checkpoint, load_checkpoint, save_checkpoint,
)

logger = logging.getLogger("segmentation.train")
batch_logger = logging.getLogger("segmentation.trainer")


def seed_all(seed: int) -> None:
    seed %= 2**32
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _amp_dtype(config, device):
    if not config["use_amp"] or device.type != "cuda":
        return None
    if config.get("amp_dtype", "fp16") == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 requested but this GPU does not support it")
        return torch.bfloat16
    return torch.float16


def train_step(model, images, masks, criterion, optimizer, device, scaler, amp_dtype):
    """Run one optimizer step. D16 keeps the three loss components for logging."""
    images = images.to(device, non_blocking=True)
    masks = masks.to(device, non_blocking=True)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
        logits = model(images)
        if isinstance(criterion, D16Loss):
            losses = criterion.components(logits, masks)
        else:
            losses = (criterion(logits, masks),)

    values = torch.stack(losses).detach()
    if not torch.isfinite(values).all():
        raise FloatingPointError("Non-finite training loss before optimizer step")
    scaler.scale(losses[0]).backward()
    if isinstance(criterion, D16Loss) and not scaler.is_enabled():
        # An infinite norm limit checks the gradients without reducing their size.
        nn.utils.clip_grad_norm_(model.parameters(), math.inf, error_if_nonfinite=True)
    scaler.step(optimizer)
    scaler.update()
    return values.cpu().tolist()


def train_epoch(model, data_loader, loss_function, optimizer, device, scaler,
                progress=None, amp_dtype=None):
    model.train()
    d16 = isinstance(loss_function, D16Loss)
    if d16:
        # Count batches equally, as in the original D16 measurement.
        supervised = ((loss_function.mass > 0) | (loss_function.aux_lut != IGNORE_INDEX)).cpu()
        components = np.zeros(3)
    else:
        weights = loss_function.weight
        weights = weights.detach().cpu().double() if weights is not None else None

    processed = 0
    total_loss = total_mass = last_update = 0.0
    for batch, (images, masks) in enumerate(data_loader, 1):
        processed += len(images)
        mass = int(supervised[masks].any()) if d16 else batch_mass(masks, weights)
        if not mass:
            continue
        loss, *parts = train_step(model, images, masks, loss_function, optimizer, device, scaler, amp_dtype)
        if d16:
            components += parts
        total_loss += loss * mass
        total_mass += mass
        if batch % 10 == 0:
            batch_logger.debug("Batch %d/%d | loss %.4f | mean %.4f",
                               batch, len(data_loader), loss, total_loss / total_mass)
        if progress is not None:
            now = perf_counter()
            if now - last_update >= 0.2 or batch == len(data_loader):
                progress(batch, processed, total_loss / total_mass)
                last_update = now

    if not total_mass:
        raise ValueError("No labeled training pixels")
    if d16:
        logger.info("Training | CE %.5f | Dice %.5f | BCE %.5f", *(components / total_mass))
    return total_loss / total_mass


def _prepare_data(project_root, full_config, labels, global_samples=None, groups=()):
    config = full_config["training"]
    if config["taxonomy"] == "d10_b":
        return b_loaders(project_root, config)
    patch_mode = config["input_mode"] == "patch"
    image_size = tuple(config["patch_size" if patch_mode else "image_size"])
    if config["dataset_mode"] == "global":
        # Only the fixed training and validation splits enter the loader and its fingerprint.
        selected = {s: global_samples[s] for s in ("train", "validation")}
        key = get_cache_fingerprint(selected, labels.color_to_id, image_size, patch_mode)
        schema = (project_root / GLOBAL_DATA / POOL_FILE).read_bytes()
        if config["taxonomy"] == "d16":
            # Native label identity and review rules affect D16 targets.
            schema += (project_root / "datasets/pairs.csv").read_bytes()
        fingerprint = hashlib.sha256(key.encode() + schema).hexdigest()
        logger.info("Global sources: %d train, %d validation. On-demand image decoding.",
                    len(selected["train"]), len(selected["validation"]))
        # The converter writes all void pixels as 255. Global ID 0 is paved-area.
        scenes = training_scenes(project_root) if config["patch_sampling"] else None
        priority = tuple(labels.name_to_id[k] for k in ("person", "vehicle"))
        focus = sampling_ids(config, labels.name_to_id, groups)
        loaders = build_global_dataloaders(selected, config, labels.num_classes,
                                           scenes=scenes, priority=priority, focus=focus,
                                           d16_root=project_root)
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
    if full_config["training"]["taxonomy"] == "d10_b":
        data = d10.data_path(full_config["training"])
        files = ["manifest.csv", "mapping.csv", "counts.csv", "validation.json"]
        if data != d10.DATA:
            files.extend(["hard_boxes.csv", "segfly_sources.csv", "patch_index.npz"])
        for name in files:
            shutil.copyfile(project_root / data / name, run / name)
        return
    if full_config["training"]["dataset_mode"] == "global":
        for name in ("manifest.csv", GLOBAL_CSV, POOL_FILE, "summary.json"):
            shutil.copyfile(project_root / GLOBAL_DATA / name, run / name)
        return
    shutil.copyfile(project_root / "metadata/manifest.csv", run / "manifest.csv")
    shutil.copyfile(config_dir(project_root) / GLOBAL_CSV, run / GLOBAL_CSV)
    if full_config["huggingface"]["enabled"]:
        shutil.copyfile(
            external_manifest_path(project_root, full_config), run / "external_manifest.csv"
        )


def _resume(run, previous, config, fingerprint, model, device, optimizer, scaler, scheduler, criterion):
    state = load_checkpoint(run / "checkpoints/last.pt", model, device, optimizer, scaler,
                            d16=isinstance(criterion, D16Loss))
    if isinstance(criterion, D16Loss):
        if state["taxonomy"] != criterion.taxonomy or state["loss_config"] != LOSS_CONFIG:
            raise ValueError("D16 supervision changed since the checkpoint")
    if state["fingerprint"] != fingerprint:
        raise ValueError("Dataset changed since checkpoint")
    start = state["epoch"]
    if config["epochs"] <= start:
        raise ValueError(f"Set epochs above {start} to resume")

    if scheduler is not None:
        scheduler.load_state_dict(state["scheduler"])
    logger.info("Resuming after epoch %d", start)
    # Older checkpoints recorded the batch size only in the run configuration.
    last_batch = state.get("batch_size", previous["batch_size"])
    last_amp = state.get("use_amp", bool(state.get("scaler_state_dict")))
    before = state.get("amp_dtype", "fp16") if last_amp else "fp32"
    after = config["amp_dtype"] if _amp_dtype(config, device) is not None else "fp32"
    if (last_batch, before) != (config["batch_size"], after):
        logger.warning(
            "Training settings changed after epoch %d: batch_size %d -> %d, precision %s -> %s.",
            start, last_batch, config["batch_size"], before, after,
        )
    if config["patch_sampling"] and any(
        previous.get(k) != config.get(k) for k in ("class_aware_fraction", "sampling_classes")
    ):
        logger.info("Sampling targets or fraction changed after epoch %d. Starting a new sampling policy.", start)
    shutil.copyfile(CONFIG_PATH, run / f"resume_{start}.yml")
    return state


def _supervision(config, labels, counts_or_weights, groups, device):
    """Keep the 23 source-pool IDs separate from the model's output channels."""
    if config["taxonomy"] == "d10_b":
        return d10.B10Loss(counts_or_weights).to(device), d10.NAMES, counts_or_weights.tolist(), None
    if config["taxonomy"] == "d16":
        criterion = D16Loss(counts_or_weights, config["class_weight_cap"]).to(device)
        names = [*LABELS, "rough terrain (aux)"]
        return criterion, names, criterion.display_weights, PALETTE

    weights = counts_or_weights.to(device)
    if groups:
        criterion = GroupedCrossEntropy(weights, groups)
    else:
        criterion = nn.CrossEntropyLoss(weight=weights, ignore_index=IGNORE_INDEX)
    return criterion, [label.name for label in labels.labels], weights.tolist(), labels.color_to_id


def _log_configuration(config, model, names, device, amp_dtype, train, validation):
    logger.info("%s %s | %d parameters | %d outputs | %s | %s",
                config["model"], config["taxonomy"], sum(p.numel() for p in model.parameters()),
                len(names), device, amp_dtype or torch.float32)
    logger.info("Training %d/%d samples, %d batches | validation %d samples, %d batches | batch %d",
                len(train.sampler), len(train.dataset), len(train),
                len(validation.dataset), len(validation), config["batch_size"])
    if config["taxonomy"] == "d10_b":
        if d10.data_path(config) != d10.DATA:
            logger.info("B · weighted CE + Dice · 60% base / 30% SegFly / 10% reviewed · native 500x750")
        else:
            logger.info("B · weighted CE + Dice · 80% normal + 20% pixel-aware · native 500x750")
    elif config["patch_sampling"] and config["class_aware_fraction"]:
        logger.info("Class-aware sampling up to %.1f%% for %s",
                    100 * config["class_aware_fraction"], ", ".join(config["sampling_classes"]))
    if config["taxonomy"] == "d16":
        logger.info("D16 | 0.5 grouped CE + 0.5 exact Dice + 0.2 rough BCE | fixed Adam learning rate")


def _log_epoch(record, epochs, speed, names, metrics):
    logger.info(
        "Epoch [%d/%d] | Train Loss: %.6f | Val Loss: %.6f",
        record["epoch"], epochs, record["train_loss"], record["val_loss"],
    )
    logger.info("Train Time: %.2fs", record["train_time"])
    logger.info("Validation Time: %.2fs", record["validation_time"])
    logger.info("Throughput: %.2f samples/s", speed)
    logger.info("Pixel Accuracy: %.2f%%", record["pixel_accuracy"] * 100)
    logger.info("Mean IoU: %.2f%%", record["mean_iou"] * 100)
    if "false_safe_rate" in metrics:
        logger.info("False Safe Rate %.3f%% | Landing Recall %.3f%% | semantic mIoU %.3f%%",
                    100 * metrics["false_safe_rate"], 100 * metrics["landing_recall"],
                    100 * metrics["semantic_miou"])
    if "ce_loss" in metrics:
        logger.info("Validation | CE %.5f | Dice %.5f | BCE %.5f",
                    metrics["ce_loss"], metrics["dice_loss"], metrics["bce_loss"])
        logger.info("Recall | person %.2f%% | vehicle %.2f%%",
                    metrics["person_recall"] * 100, metrics["vehicle_recall"] * 100)
    for name, iou in zip(names, metrics["class_iou"], strict=True):
        logger.debug("%s IoU %.2f%%", name, iou * 100)


def _run_epoch(
    epoch, config, model, device, train_loader, val_loader, names,
    optimizer, scaler, loss_function, history, report,
):
    """Run both phases; a user stop request is handled only after checkpointing."""
    amp_dtype = _amp_dtype(config, device)
    seed = config["seed"] + epoch - 1
    seed_all(seed)
    train_loader.sampler.set_epoch(seed)
    if config["taxonomy"] == "d10_b":
        audit = train_loader.sampler.audit
        if "mix" in audit:
            logger.info("Training pools %s", audit["mix"])
        logger.info("Sampling %d normal + %d pixel-aware · %d photos · %d unique patches",
                    audit["normal"], audit["pixel_aware"], audit["photos"], audit["unique"])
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
        progress=training_progress if report else None, amp_dtype=amp_dtype,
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
        model, val_loader, loss_function, device, len(names), amp_dtype is not None,
        amp_dtype=amp_dtype or torch.float16,
        progress=(lambda batch, seen, avg: report(batch=batch, val_loss=avg)) if report else None,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    validation_time = perf_counter() - validation_start
    if not math.isfinite(metrics["mean_iou"]):
        raise ValueError("Non-finite validation mIoU")

    history.update(epoch, train_loss, val_loss, metrics, train_time, lr, validation_time)
    _log_epoch(history.records[-1], config["epochs"], speed, names, metrics)
    return metrics


def run_training(full_config, project_root, run, previous, report, stop):
    config = full_config["training"]
    seed_all(config["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    # 1. Source labels describe disk masks. Output names describe model channels.
    d16 = config["taxonomy"] == "d16"
    b = config["taxonomy"] == "d10_b"
    samples, groups = None, {}
    if b:
        d10.check_baseline(project_root)
        labels = None
    elif config["dataset_mode"] == "global":
        labels, samples, groups = load_global(project_root, training_only=True)
    else:
        labels = global_labels(project_root)
    if previous is not None and not b:
        labels.check_snapshot(run)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if b and (device.type != "cuda" or _amp_dtype(config, device) != torch.bfloat16):
        raise RuntimeError("B requires a CUDA device with BF16 support")
    train_loader, val_loader, stats, fingerprint = _prepare_data(
        project_root, full_config, labels, samples, groups)
    criterion, names, weights, palette = _supervision(config, labels, stats, groups, device)
    if report:
        report(labels=names, weights=weights, device=device.type)

    # 2. Reproduce the fixed Adam rate for D16. Standard runs keep their scheduler.
    model = build_model(config["model"], len(names), config["base_channels"])
    if config["init_checkpoint"]:
        path = project_root / config["init_checkpoint"]
        if b:
            source_epoch = d10.initial_weights(path, model)
            logger.info("B fine-tuning from epoch %d with fresh Adam and scheduler", source_epoch)
        else:
            initialize_from_checkpoint(path, model, labels, d16=d16)
        logger.info("Initialized weights from %s", path)
    model.to(device)
    if b:
        model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], **({"fused": True} if b else {}))
    amp_dtype = _amp_dtype(config, device)
    scaler = GradScaler("cuda", enabled=amp_dtype == torch.float16)
    scheduler = None
    if not d16:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=config["lr_factor"], patience=config["lr_patience"],
            threshold=0.0, min_lr=config["min_lr"], cooldown=config["lr_cooldown"],
        )
    _log_configuration(config, model, names, device, amp_dtype, train_loader, val_loader)

    # 3. Restore the training state and the best available checkpoint.
    history = TrainingHistory()
    start = 0
    best_miou, best_epoch, ious = float("-inf"), None, None
    if previous is not None:
        state = _resume(run, previous, config, fingerprint, model, device, optimizer, scaler,
                        scheduler, criterion)
        start = state["epoch"]
        history.records = state["records"]
        best_miou, best_epoch = state["best_miou"], state["best_epoch"]
        ious = state["val_metrics"]["class_iou"]
        del state
    else:
        _snapshot_inputs(project_root, run, full_config)
        if d16:
            (run / "d16.json").write_text(json.dumps(criterion.taxonomy, indent=2), encoding="utf8")
        if config["resume_checkpoint"]:
            path = project_root / config["resume_checkpoint"]
            history.records, ious, best_path, best_epoch = import_d16_checkpoint(
                path, model, optimizer, scaler, config, criterion)
            start = history.records[-1]["epoch"]
            best_miou = history.records[best_epoch - 1]["mean_iou"]
            (run / "checkpoints").mkdir(exist_ok=True)
            shutil.copyfile(best_path, run / "checkpoints/best.pt")
            logger.info("Restored weights and Adam from %s at epoch %d", path, start)
            logger.info("Best available checkpoint at epoch %d from %s", best_epoch, best_path)

    logger.info("Run: %s", run)
    if report:
        report(history=list(history.records), start=start, epoch=start, best=best_miou,
               best_epoch=best_epoch, ious=ious, train_batches=len(train_loader),
               val_batches=len(val_loader))
    extra = d10.checkpoint_metadata(config) if b else {}
    if d16:
        extra = dict(taxonomy=criterion.taxonomy, loss_config=LOSS_CONFIG, num_classes=len(names),
                     stage="complete", seed=config["seed"], patch_size=config["patch_size"])

    # 4. Each completed epoch ends with validation and an atomic checkpoint.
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
            epoch, config, model, device, train_loader, val_loader, names,
            optimizer, scaler, criterion, history, report,
        )
        score = metrics["mean_iou"]
        if b:
            extra["sampling"] = train_loader.sampler.audit
            if report:
                report(confusion=metrics["confusion"], false_safe_rate=metrics["false_safe_rate"],
                       landing_recall=metrics["landing_recall"])
        record = history.records[-1]
        if scheduler is not None:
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
                best_miou=best_miou, best_epoch=best_epoch,
                scheduler=scheduler.state_dict() if scheduler is not None else None,
                records=history.records, class_weights=weights, batch_size=config["batch_size"],
                use_amp=amp_dtype is not None, amp_dtype=config["amp_dtype"],
                model_name=config["model"], fingerprint=fingerprint, **extra,
            )
            logger.debug("Checkpoint saved: %s.pt", name)
        if b:
            # last.pt is replaced atomically each epoch. Preserve each completed state.
            directory = run / "checkpoints"
            saved = directory / f"epoch_{epoch:03d}.pt"
            try:
                saved.hardlink_to(directory / "last.pt")
            except OSError:
                shutil.copyfile(directory / "last.pt", saved)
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
    if b:
        if stopped or (stop is not None and stop.is_set()):
            return "Stopped"
        del optimizer, train_loader
        return _compare_b(project_root, run, model, val_loader, config, device, report, stop)
    load_checkpoint(run / "checkpoints/best.pt", model, device, d16=d16)
    save_predictions(
        model, val_loader.dataset, palette, device, run / "predictions",
        num_samples=config["prediction_samples"], use_amp=amp_dtype is not None,
        amp_dtype=amp_dtype or torch.float16, loss_function=criterion,
    )
    return "Stopped" if stopped else "Completed"


def b_dashboard_info(settings):
    """Use the same actual loaders as training without creating a run or a model."""
    root = PROJECT_ROOT
    d10.check_baseline(root)
    cfg = settings["training"]
    train, val, weights, _ = _prepare_data(root, settings, None)
    initial = d10.initial_weights(root / cfg["init_checkpoint"]) if cfg.get("init_checkpoint") else None
    return dict(dataset=d10.data_path(cfg).name, mix=train.sampler.audit.get("mix"), init_epoch=initial,
                resume_run=cfg["resume_run"],
                epochs=cfg["epochs"], batch_size=cfg["batch_size"], patch_size=cfg["patch_size"],
                learning_rate=cfg["learning_rate"], names=d10.NAMES, weights=weights.tolist(),
                train_batches=len(train), val_batches=len(val), train_samples=len(train.sampler),
                val_samples=len(val.dataset), train_frames=len(train.dataset.rows), val_frames=len(val.dataset.rows))


def _compare_b(root, run, model, validation, config, device, report, stop):
    """No test data until the best validation checkpoint has been fixed."""
    test, digest = b_dataset(root, config, "test")
    test_loader = torch.utils.data.DataLoader(test, batch_size=config["batch_size"], shuffle=False,
                                              pin_memory=True, num_workers=min(1, config["num_workers"]))
    keys = ("mean_iou", "false_safe_rate", "landing_recall", "semantic_miou")
    result = {"validation": {}, "test": {}}
    for name, path in (("B44", d10.check_baseline(root)), ("Yeni B", run / "checkpoints/best.pt")):
        state = load_checkpoint(path, model, device)
        if name == "Yeni B" and state["fingerprint"] != digest:
            raise ValueError("B dataset changed during training")
        epoch = state.get("epoch")
        del state
        for split, loader in (("validation", validation), ("test", test_loader)):
            previews = None
            if name == "Yeni B" and config["prediction_samples"]:
                previews = BPreviews(loader.dataset, run / "predictions" / split,
                                     config["prediction_samples"], epoch)
            def progress(batch, seen, avg):
                if stop is not None and stop.is_set():
                    raise InterruptedError()
                if report and (batch == 1 or batch % 10 == 0 or batch == len(loader)):
                    report(phase=f"{name} · {split}", batch=batch, batches=len(loader))
            try:
                _, scores = evaluate_b(model, loader, device, True, torch.bfloat16, progress=progress)
                if previews is not None:
                    def show_prediction(done, total):
                        if report:
                            report(phase=f"Yeni B · {split} · Hann", batch=done, batches=total)
                    show_prediction(0, len(previews.indices))
                    previews.predict(model, device, stop=stop, progress=show_prediction)
            except InterruptedError:
                if stop is not None and stop.is_set():
                    return "Stopped"
                raise
            result[split][name] = scores
            logger.info("%s %s · mIoU %.3f%% · FSR %.3f%% · Recall %.3f%%",
                        name, split, *(scores[k] * 100 for k in keys[:3]))
    lines = ["# B44 ve yeni B", "", "İki model de aynı 500 × 750 yamalarda değerlendirildi. "
             "Çakışan pikseller özgün çözünürlükte tek kez sayıldı. Farklar yüzde puanıdır.", "",
             "| Bölüm | Model | Karar mIoU | False Safe Rate ↓ | Landing Recall | 10 sınıf mIoU |",
             "|---|---|---:|---:|---:|---:|"]
    for split, row in result.items():
        for model_name in ("B44", "Yeni B"):
            lines.append(f"| {split} | {model_name} | " + " | ".join(f"{row[model_name][k]:.3%}" for k in keys) + " |")
        row["delta"] = {k: row["Yeni B"][k] - row["B44"][k] for k in keys}
        lines.append(f"| {split} | Fark | " + " | ".join(f"{100*row['delta'][k]:+.3f}" for k in keys) + " |")
    if config["prediction_samples"]:
        lines.extend(["", "Örnek görseller %50 örtüşme ve Hann ağırlıklarıyla ayrıca üretildi. "
                      "Tablodaki ölçümler iki model için aynı standart ızgarayı kullanır."])
    lines.extend(BPreviews.report_links(run))
    (run / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    (run / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    return "Completed"


def main(report=None, stop=None, log_handler=None):
    full_config = load_config()
    config = full_config["training"]
    project_root = PROJECT_ROOT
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
        if config["taxonomy"] == "d16":
            title += " · D16"
        elif config["taxonomy"] == "d10_b":
            title += " · B · 500 × 750"
        title += f" · Batch {config['batch_size']}"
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

        settings = load_config()
        if settings["training"]["taxonomy"] == "d10_b":
            def confirmed_job(report, stop, handler):
                if settings != load_config():
                    raise ValueError("Ayarlar değişti. train.py dosyasını yeniden açın.")
                return main(report, stop, handler)

            raise SystemExit(launch(confirmed_job, b_info=b_dashboard_info(settings)))
        raise SystemExit(launch(main))
