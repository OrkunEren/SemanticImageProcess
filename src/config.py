from math import isfinite
from pathlib import Path

import yaml


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yml"


def load_config(path: Path = CONFIG_PATH) -> dict:
    with path.open(encoding="utf-8-sig") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    prep = config.get("preparation")
    train = config.get("training")
    if not isinstance(prep, dict) or not isinstance(train, dict):
        raise ValueError(f"{path}: preparation and training sections are required")

    for section, key, minimum in (
        (prep, "validation_workers", 1),
        (train, "batch_size", 1),
        (train, "num_workers", 0),
        (train, "epochs", 1),
        (train, "prediction_samples", 0),
    ):
        value = section.get(key)
        if type(value) is not int or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")

    if type(prep.get("split_seed")) is not int:
        raise ValueError("split_seed must be an integer")
    for key in ("train_ratio", "validation_ratio"):
        ratio = prep.get(key)
        if type(ratio) not in (float, int) or not 0 < ratio < 1:
            raise ValueError(f"{key} must be between 0 and 1")
    if prep["train_ratio"] + prep["validation_ratio"] >= 1:
        raise ValueError("Split ratios must leave room for test samples")

    size = train.get("image_size")
    if not isinstance(size, list) or len(size) != 2 or any(
        type(n) is not int or n <= 0 for n in size
    ):
        raise ValueError("image_size must contain two positive integers")
    rate = train.get("learning_rate")
    if type(rate) not in (int, float) or not isfinite(rate) or rate <= 0:
        raise ValueError("learning_rate must be positive and finite")
    if type(train.get("use_amp")) is not bool:
        raise ValueError("use_amp must be true or false")
    # Preserve PyTorch defaults for runs saved before these options existed.
    minimum_lr = train.setdefault("min_lr", 0.0)
    if type(minimum_lr) not in (int, float) or not isfinite(minimum_lr) or not 0 <= minimum_lr <= rate:
        raise ValueError("min_lr must be between 0 and learning_rate")
    train.setdefault("lr_cooldown", 0)
    for key in ("seed", "lr_patience", "early_stop_patience", "lr_cooldown"):
        if type(train.get(key)) is not int or train[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    if type(train.get("lr_factor")) not in (int, float) or not 0 < train["lr_factor"] < 1:
        raise ValueError("lr_factor must be between 0 and 1")
    if type(train.get("augmentation")) is not bool:
        raise ValueError("augmentation must be true or false")
    run = train.get("resume_run")
    if run is not None and (not isinstance(run, str) or not run or
                            Path(run).name != run or run == ".."):
        raise ValueError("resume_run must be a run folder name or null")
    # Old run configurations used unweighted cross entropy.
    cap = train.setdefault("class_weight_cap", 1.0)
    if type(cap) not in (int, float) or not isfinite(cap) or cap < 1:
        raise ValueError("class_weight_cap must be finite and at least 1")
    # Saved runs predating model selection used SimpleCNN.
    if train.setdefault("model", "SimpleCNN") not in ("SimpleCNN", "UNet"):
        raise ValueError("training.model must be SimpleCNN or UNet")
    return config
