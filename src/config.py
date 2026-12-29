"""Shared settings for data preparation, imports and training."""
import logging.config
import re
from contextlib import contextmanager
from math import isfinite
from pathlib import Path

import yaml

from . import config_dir


CONFIG_PATH = config_dir() / "config.yml"
LOGGING_PATH = CONFIG_PATH.with_name("logging.yml")


class _ConfigLoader(yaml.SafeLoader):
    """Reject two different assignments to the same source label in YAML."""

    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise ValueError(f"Duplicate YAML key in mapping at line {node.start_mark.line + 1}")
        return mapping


def _validate_huggingface(settings: dict) -> None:
    if not isinstance(settings, dict) or type(settings.get("enabled")) is not bool:
        raise ValueError("huggingface.enabled must be true or false")
    sources = settings.setdefault("sources", [])
    if not isinstance(sources, list) or (settings["enabled"] and not sources):
        raise ValueError("Set huggingface.sources to a nonempty list of datasets")
    if settings.keys() - {"enabled", "sources"}:
        raise ValueError("Put Hugging Face dataset settings under huggingface.sources")
    allowed = {"dataset", "subset", "split", "revision", "image_column", "mask_column",
               "max_images", "filters", "class_map", "scan_limit", "parquet_shards",
               "parquet_budget_mib", "max_per_scene", "near_duplicate_similarity",
               "min_labeled_fraction", "min_class_fraction", "target_images"}
    for i, src in enumerate(sources):
        key = f"huggingface.sources[{i}]"
        if not isinstance(src, dict) or src.keys() - allowed:
            raise ValueError(f"{key}: invalid source or unknown option")
        src.setdefault("split", "train")
        src.setdefault("image_column", "image")
        src.setdefault("mask_column", "label")
        for field in ["dataset", "image_column", "mask_column", "split", "subset", "revision"]:
            if field in ("subset", "revision") and src.get(field) is None:
                continue
            value = src.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key}.{field} must be a nonempty string")
        if not re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*", src["dataset"]):
            raise ValueError(f"{key}.dataset must be a Hugging Face owner/repository ID")
        if not re.fullmatch(r"train(?:ing)?(?:[_-][\w.-]+)?", src["split"]):
            raise ValueError(f"{key}.split must select a training split")
        if src["image_column"] == src["mask_column"]:
            raise ValueError(f"{key}: image_column and mask_column must differ")
        limit = src.get("max_images")
        if type(limit) is not int or limit < 1:
            raise ValueError(f"{key}.max_images must be a positive integer")
        scan = src.setdefault("scan_limit", max(100, 20 * limit))
        if type(scan) is not int or scan < limit:
            raise ValueError(f"{key}.scan_limit must be an integer >= max_images")
        for field in ("max_per_scene", "parquet_shards", "parquet_budget_mib"):
            if field in src and (type(src[field]) is not int or src[field] <= 0):
                raise ValueError(f"{key}.{field} must be a positive integer")
        for field in ("min_labeled_fraction", "min_class_fraction", "near_duplicate_similarity"):
            if field in src and (type(src[field]) not in (int, float) or not 0 < src[field] <= 1):
                raise ValueError(f"{key}.{field} must be in (0, 1]")
        if "parquet_shards" in src or "parquet_budget_mib" in src:
            if src["dataset"].casefold() != "markus-42/segfly":
                raise ValueError(f"{key}: Parquet sampling is specific to SegFly")
            src.setdefault("parquet_shards", 30)
            src.setdefault("parquet_budget_mib", 512)
        targets = src.get("target_images", {})
        if not isinstance(targets, dict) or any(
                not isinstance(name, str) or type(n) is not int or not 1 <= n <= limit
                for name, n in targets.items()):
            raise ValueError(f"{key}.target_images must map class names to counts in 1..max_images")
        filters = src.setdefault("filters", {})
        if not isinstance(filters, dict):
            raise ValueError(f"{key}.filters must be a mapping")
        for field, v in filters.items():
            choices = v if isinstance(v, list) else [v]
            if (not isinstance(field, str) or not field or not choices or
                    any(type(c) not in (str, int, float, bool) for c in choices)):
                raise ValueError(f"{key}.filters needs scalar values or nonempty lists")
            filters[field] = choices
        mapping = src.get("class_map")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError(f"{key}.class_map must map mask IDs or RGB triples to global IDs or names")
        if any(type(k) not in (int, str) or
               not (type(v) is int or isinstance(v, str) and v.strip())
               for k, v in mapping.items()):
            raise ValueError(f"{key}.class_map requires a source ID/color and a global ID/name")
        src["class_map"] = {str(k): v for k, v in mapping.items()}
        if len(src["class_map"]) != len(mapping):
            raise ValueError(f"{key}.class_map contains duplicate keys")


def _validate_start(train: dict) -> None:
    """An existing run, an imported D16 checkpoint and weight transfer are distinct."""
    run = train.setdefault("resume_run", None)
    if run is not None and (not isinstance(run, str) or not run or
                            Path(run).name != run or run == ".."):
        raise ValueError("resume_run must be a run folder name or null")
    for key in ("init_checkpoint", "resume_checkpoint"):
        value = train.setdefault(key, None)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{key} must be a checkpoint path or null")

    if sum(train[k] is not None for k in ("resume_run", "init_checkpoint", "resume_checkpoint")) > 1:
        raise ValueError("Choose only one of resume_run, init_checkpoint or resume_checkpoint")
    if train["resume_checkpoint"] and train["taxonomy"] != "d16":
        raise ValueError("resume_checkpoint requires D16")


def load_config(path: Path = CONFIG_PATH) -> dict:
    with path.open(encoding="utf-8-sig") as file:
        config = yaml.load(file, Loader=_ConfigLoader)

    if not isinstance(config, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    prep = config.get("preparation")
    train = config.get("training")
    if not isinstance(prep, dict) or not isinstance(train, dict):
        raise ValueError(f"{path}: preparation and training sections are required")
    _validate_huggingface(config.setdefault("huggingface", {"enabled": False}))
    mode = train.setdefault("dataset_mode", "legacy")
    if mode not in ("legacy", "global"):
        raise ValueError("training.dataset_mode must be legacy or global")
    if mode == "global" and config["huggingface"]["enabled"]:
        raise ValueError("Global mode uses datasets/pairs.csv. Disable the legacy Hugging Face overlay.")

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
    if train.setdefault("amp_dtype", "fp16") not in ("fp16", "bf16"):
        raise ValueError("training.amp_dtype must be fp16 or bf16")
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
    # Old run configurations used unweighted cross entropy.
    cap = train.setdefault("class_weight_cap", 1.0)
    if type(cap) not in (int, float) or not isfinite(cap) or cap < 1:
        raise ValueError("class_weight_cap must be finite and at least 1")
    # Saved runs predating model selection used SimpleCNN.
    if train.setdefault("model", "SimpleCNN") not in ("SimpleCNN", "UNet"):
        raise ValueError("training.model must be SimpleCNN or UNet")
    # All UNet runs saved before width selection started with 32 channels.
    width = train.setdefault("base_channels", 32)
    if type(width) is not int or width <= 0 or width % 8:
        raise ValueError("training.base_channels must be a positive multiple of 8 for GroupNorm")
    # Runs saved without a mode used whole-image resizing.
    if train.setdefault("input_mode", "resize") not in ("resize", "patch"):
        raise ValueError("input_mode must be resize or patch")
    sampling = train.setdefault("patch_sampling", False)
    if type(sampling) is not bool:
        raise ValueError("training.patch_sampling must be true or false")
    if sampling and (mode != "global" or train["input_mode"] != "patch"):
        raise ValueError("patch_sampling requires dataset_mode: global and input_mode: patch")
    fraction = train.setdefault("class_aware_fraction", 0.0)
    if type(fraction) not in (int, float) or not 0 <= fraction <= 1:
        raise ValueError("training.class_aware_fraction must be a number in [0, 1]")
    targets = train.setdefault("sampling_classes", [])
    if (not isinstance(targets, list)
            or any(not isinstance(t, str) or not t.strip() for t in targets)
            or len(set(targets)) != len(targets) or (sampling and fraction and not targets)):
        raise ValueError("training.sampling_classes must list unique class names when enabled")
    patch = train.setdefault("patch_size", [500, 750])
    if not isinstance(patch, list) or len(patch) != 2 or any(
        type(n) is not int or n <= 0 for n in patch
    ):
        raise ValueError("patch_size must contain two positive integers")
    taxonomy = train.setdefault("taxonomy", "standard")
    if taxonomy not in ("standard", "d16", "d10_b"):
        raise ValueError("training.taxonomy must be standard, d16 or d10_b")
    if taxonomy == "d10_b":
        if (mode != "global" or train["input_mode"] != "patch" or train["model"] != "UNet"
                or not sampling or patch != [500, 750] or train["batch_size"] != 4 or fraction != 0.20):
            raise ValueError("B sampling requires global UNet, 500x750 patches, batch 4 and 20% pixel-aware sampling")
        version = train.setdefault("b_dataset", "d10_b_roof_v2")
        if version not in ("d10_b_roof_v2", "d10_b_segfly_v4"):
            raise ValueError("Unknown B dataset")
        if train.get("init_checkpoint") and version != "d10_b_segfly_v4":
            raise ValueError("Use resume_run for a B run. B44 is reserved for evaluation.")
    if taxonomy == "d16" and (mode != "global" or train["input_mode"] != "patch" or train["model"] != "UNet"):
        raise ValueError("D16 requires global data, patch input and a UNet")
    _validate_start(train)
    return config


def sampling_ids(config, name_to_id, coarse=()):
    """Resolve exact sampling targets in the active vocabulary, including class zero."""
    if not config.get("patch_sampling") or not config.get("class_aware_fraction"):
        return ()
    ids = []
    for name in config["sampling_classes"]:
        if name not in name_to_id or name_to_id[name] in coarse:
            raise ValueError(f"sampling_classes needs an exact label, got {name!r}")
        ids.append(name_to_id[name])
    return tuple(ids)


def validate_resume_config(previous: dict, current: dict) -> None:
    """Check normalized training settings before preparing any data."""
    mutable = {"resume_run", "init_checkpoint", "resume_checkpoint", "epochs",
               "early_stop_patience", "prediction_samples",
               "batch_size", "use_amp", "amp_dtype", "class_aware_fraction", "sampling_classes"}
    mutable.add("image_size" if current["input_mode"] == "patch" else "patch_size")
    if current["model"] == "SimpleCNN":
        mutable.add("base_channels")
    for key, value in current.items():
        if key not in mutable and previous.get(key) != value:
            raise ValueError(
                f"Cannot resume with {key}={value!r}. Restore {key}={previous.get(key)!r} "
                "or set resume_run to null to start a new run."
            )


@contextmanager
def logged_job(path: Path, extra_handler=None):
    with LOGGING_PATH.open(encoding="utf-8-sig") as stream:
        settings = yaml.safe_load(stream)
    path.parent.mkdir(parents=True, exist_ok=True)
    settings["handlers"]["file"]["filename"] = str(path)
    logging.config.dictConfig(settings)
    log = logging.getLogger("segmentation")
    if extra_handler is not None:
        log.addHandler(extra_handler)
    try:
        log.info("Log file: %s", path)
        yield
    except KeyboardInterrupt:
        log.warning("Interrupted by user")
        raise
    except Exception:
        log.exception("Job failed")
        raise
    else:
        log.info("Job completed")
    finally:
        for handler in list(log.handlers):
            log.removeHandler(handler)
            handler.close()
