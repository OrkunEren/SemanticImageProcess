"""Validation metrics, training history and qualitative segmentation output."""
import csv
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, SequentialSampler

from .b_prediction import landing_decision, predict_b_image
from .d10 import B10Loss, DECISION_COLORS, GROUPS, SEMANTIC_COLORS
from .d16 import D16Loss, LABELS, PALETTE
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
    """Rows are ground truth and columns are predictions. Count each pixel once."""

    def __init__(self, num_classes: int, device: torch.device):
        self.matrix = torch.zeros((num_classes, num_classes), dtype=torch.int64, device=device)

    def reset(self) -> None:
        self.matrix.zero_()

    @torch.no_grad()
    def update(self, predictions: torch.Tensor, targets: torch.Tensor) -> None:
        if predictions.ndim == targets.ndim + 1:
            predictions = predictions.argmax(dim=1)
        if predictions.shape != targets.shape:
            raise ValueError("Prediction and target dimensions differ")
        classes = len(self.matrix)
        # Flatten each (truth, prediction) pair into one bin. Ignore ID 255
        # falls outside the first classes² bins for every supported vocabulary.
        bins = targets.long() * classes + predictions
        counts = torch.bincount(bins.flatten(), minlength=classes ** 2)
        self.matrix += counts[:classes ** 2].reshape_as(self.matrix)

    def compute(self, *, supported_only=False) -> dict:
        matrix = self.matrix.cpu().double()
        support = matrix.sum(dim=1)
        correct = matrix.diag()
        union = support + matrix.sum(dim=0) - correct
        iou = correct / union  # Undefined when both truth and prediction are absent.
        # Historical global scores include false-positive-only classes. D16 uses
        # the same set of classes with labeled pixels throughout validation.
        included = support > 0 if supported_only else union > 0
        return {
            "pixel_accuracy": (correct.sum() / support.sum()).item(),
            "mean_iou": iou[included].mean().item(),
            "class_iou": iou.tolist(),
        }


def validation_step(
    model: nn.Module,
    images: torch.Tensor,
    masks: torch.Tensor,
    loss_function: nn.Module,
    device: torch.device,
    metrics: SegmentationMetrics,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
) -> float:
    images = images.to(device, non_blocking=True)
    masks = masks.to(device, non_blocking=True)
    with torch.autocast(
        device_type=device.type, dtype=amp_dtype, enabled=use_amp and device.type == "cuda"
    ):
        predictions = model(images)
        loss = loss_function(predictions, masks)
    classes = predictions.argmax(dim=1)
    if isinstance(loss_function, GroupedCrossEntropy):
        classes = loss_function.metric_predictions(classes, masks)
    metrics.update(classes, masks)
    return loss.item()


def _score_d16_frame(sums, coverage, raw, main, rough, exact_lut, aux_lut):
    """Resolve all overlapping tiles of one image before counting pixels."""
    if not coverage.all():
        raise ValueError("Incomplete D16 validation frame")
    # Each class has the same divisor, so argmax of sums equals argmax of means.
    prediction = sums[..., :-1].argmax(dim=-1).byte().cpu()
    terrain = (sums[..., -1] > 0.5 * coverage).cpu()
    # Limit the temporary long tensors used for indexing and counting.
    for start in range(0, raw.shape[0], 512):
        rows = slice(start, start + 512)
        labels = raw[rows].long()
        main.update(prediction[rows], exact_lut[labels])
        rough.update(terrain[rows], aux_lut[labels])


def _d16_scores(main, rough, losses):
    metrics = main.compute(supported_only=True)
    matrix = main.matrix.double()
    metrics["pixels"] = int(matrix.sum())
    metrics["confusion_matrix"] = main.matrix.tolist()
    # The auxiliary output is scored independently, outside the semantic mean.
    metrics["rough_iou"] = rough.compute()["class_iou"][1]
    metrics["class_iou"].append(metrics["rough_iou"])
    for name in ("person", "vehicle", "small vehicle"):
        key = name.replace(" ", "_")
        index = LABELS.index(name)
        row = matrix[index]
        metrics[key + "_recall"] = (row[index] / row.sum()).item()
        metrics[key + "_precision"] = (row[index] / matrix[:, index].sum()).item()
        metrics[key + "_ground"] = (row[:2].sum() / row.sum()).item()
    metrics["ce_loss"], metrics["dice_loss"], metrics["bce_loss"] = losses[1:].tolist()
    return metrics


def _validate_d16(model, loader, criterion, device, use_amp, progress, amp_dtype):
    """Use batch means for loss and exact labels at native resolution for IoU."""
    if not isinstance(loader.sampler, SequentialSampler) or loader.drop_last:
        raise ValueError("D16 validation requires every patch in image order")
    dataset = loader.dataset
    main = SegmentationMetrics(len(LABELS), torch.device("cpu"))
    rough = SegmentationMetrics(2, torch.device("cpu"))
    exact_lut, aux_lut = criterion.exact_lut.cpu(), criterion.aux_lut.cpu()
    totals = np.zeros(4, dtype=np.float64)
    processed = 0
    last_update = 0.0
    sums = None

    for batch, (images, masks) in enumerate(loader, 1):
        with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp and device.type == "cuda"):
            logits = model(images.to(device, non_blocking=True)).float()
        losses = torch.stack(criterion.components(logits, masks.to(device, non_blocking=True)))
        if not (torch.isfinite(logits).all() & torch.isfinite(losses).all()):
            raise FloatingPointError(f"Non-finite D16 validation output at batch {batch}")
        totals += losses.cpu().numpy()
        semantic = logits[:, :-1].softmax(dim=1)
        terrain = logits[:, -1:].sigmoid()
        probabilities = torch.cat((semantic, terrain), dim=1).movedim(1, -1)

        for tile, mask in zip(probabilities, masks, strict=True):
            image, y, x, height, width = dataset.tile_info(processed)
            if sums is None:
                sums = tile.new_zeros((height, width, tile.shape[-1]))
                coverage = torch.zeros((height, width), dtype=torch.uint8, device=device)
                raw = torch.empty((height, width), dtype=torch.uint8)
            area = np.s_[y:y + mask.shape[0], x:x + mask.shape[1]]
            sums[area] += tile
            coverage[area] += 1
            raw[area] = mask
            processed += 1
            if processed == len(dataset) or dataset.tile_info(processed)[0] != image:
                _score_d16_frame(sums, coverage, raw, main, rough, exact_lut, aux_lut)
                sums = None

        if progress is not None:
            now = perf_counter()
            if now - last_update >= 0.2 or batch == len(loader):
                progress(batch, processed, totals[0] / batch)
                last_update = now

    if not processed or processed != len(dataset) or not main.matrix.any():
        raise ValueError("D16 validation requires complete images with exact semantic labels")
    averages = totals / len(loader)
    return float(averages[0]), _d16_scores(main, rough, averages)


class StitchedCounts:
    """Consume the complete, ordered tile stream. Targets already contain B IDs."""

    def __init__(self, data, previews=None):
        self.previews = previews
        self.xy = np.asarray(data.xy)
        self.rows = data.rows
        self.size = tuple(data.size)
        self.hist = np.zeros((256, 3, 10), dtype=np.int64)
        self.tile = self.frame = 0
        self.sums = self.labels = None

    @torch.no_grad()
    def add(self, logits, y):
        h, w = self.size
        n = len(logits)
        if (logits.shape != (n, 10, h, w) or y.shape != (n, h, w)
                or self.tile + n > len(self.xy)):
            raise ValueError("Unexpected B tile batch")
        probs = logits.softmax(dim=1, dtype=torch.float32).movedim(1, -1)
        targets = y.to(device=logits.device, dtype=torch.uint8)
        for k in range(n):
            j, top, left = map(int, self.xy[self.tile])
            if j != self.frame or j >= len(self.rows):
                raise ValueError("B tiles must be consecutive in manifest order")
            if self.sums is None:
                row = self.rows[j]
                shape = (int(row["height"]), int(row["width"]))
                self.sums = probs.new_zeros((*shape, 10))
                # 254 means uncovered. 253 marks conflicting overlap truth.
                self.labels = targets.new_full(shape, 254)
            if top < 0 or left < 0 or top + h > self.labels.size(0) or left + w > self.labels.size(1):
                raise ValueError(f"Tile outside B frame {j}")
            roi = np.s_[top:top+h, left:left+w]
            self.sums[roi].add_(probs[k])
            old = self.labels[roi]
            old.copy_(torch.where((old == 254) | (old == targets[k]), targets[k], 253))
            self.tile += 1
            if self.tile == len(self.xy) or self.xy[self.tile, 0] != j:
                self._flush()

    def _flush(self):
        # Dividing by coverage cannot change either argmax. Keep only one
        # frame in FP32 and stripe the reductions to bound temporary storage.
        counts = np.zeros_like(self.hist)
        save_frame = self.previews is not None and self.frame in self.previews.indices
        if save_frame:
            native = np.empty(tuple(self.labels.shape), dtype=np.int16)
        for start in range(0, self.labels.size(0), 192):
            band = slice(start, start + 192)
            s = self.sums[band]
            decision = landing_decision(s)
            packed = self.labels[band].short().mul_(30)
            packed.add_(decision.short(), alpha=10).add_(s.argmax(-1).short())
            packed.masked_fill_(~torch.isfinite(s[..., 0]), 252 * 30)
            flat = packed.cpu().numpy().ravel()
            if save_frame:
                native[band] = flat.reshape(-1, native.shape[1])
            counts += np.bincount(flat, minlength=counts.size).reshape(counts.shape)
        row = self.rows[self.frame]
        expected = np.zeros(256, dtype=np.int64)
        for c in (*range(10), 255):
            expected[c] = int(row[f"c{c}"])
        if not np.array_equal(counts.sum((1, 2)), expected):
            raise ValueError(f"B frame {self.frame}: coverage, predictions or target counts invalid")
        if save_frame:
            self.previews.write(self.frame, row, native)
        self.hist += counts
        self.sums = self.labels = None
        self.frame += 1

    def finish(self):
        if self.tile != len(self.xy) or self.frame != len(self.rows):
            raise ValueError("Incomplete B evaluation stream")
        return self.hist


def _b_scores(hist):
    """Reduce final class IDs into two confusion matrices, excluding 255."""
    semantic = hist[:10].sum(axis=1)
    by_class = hist[:10].sum(axis=2)
    decision = np.stack([by_class[list(group)].sum(axis=0) for group in GROUPS])
    valid = int(decision.sum())
    if not valid or valid != int(semantic.sum()) or hist[10:255].any():
        raise ValueError("B validation requires consistent, labelled native frames")

    def scores(matrix):
        hits = matrix.diagonal()
        union = matrix.sum(axis=0) + matrix.sum(axis=1) - hits
        iou = hits / np.maximum(union, 1)
        return float(iou[union > 0].mean()), iou.tolist()

    mean_iou, state_iou = scores(decision)
    semantic_miou, class_iou = scores(semantic)
    return {
        "mean_iou": mean_iou,
        "state_iou": state_iou,
        "false_safe_rate": float(decision[1, 0] / max(1, decision[1].sum())),
        "landing_recall": float(decision[0, 0] / max(1, decision[0].sum())),
        "pixel_accuracy": float(decision.trace() / valid),
        "semantic_miou": semantic_miou,
        "class_iou": class_iou,
        "confusion": decision.tolist(),
        "semantic_confusion": semantic.tolist(),
        "valid_pixels": valid,
        "ignored_pixels": int(hist[255].sum()),
    }


@torch.inference_mode()
def evaluate_b(model, data_loader, device, use_amp, amp_dtype, criterion=None, progress=None, *, previews=None):
    """Measure loss on tiles, but score B decisions and classes on stitched frames."""
    if not isinstance(data_loader.sampler, SequentialSampler) or data_loader.drop_last:
        raise ValueError("B validation requires every patch in image order")
    model.eval()
    counts = StitchedCounts(data_loader.dataset, previews)
    processed, total_loss = 0, 0.0
    for batch, (images, masks) in enumerate(data_loader, 1):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, dtype=torch.long, non_blocking=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp and device.type == "cuda"):
            logits = model(images)
        if criterion is not None:
            value = criterion(logits, masks).item()
            if not np.isfinite(value):
                raise FloatingPointError(f"Non-finite B validation loss at batch {batch}")
            total_loss += value * len(images)
        counts.add(logits, masks)
        processed += len(images)
        if progress is not None:
            progress(batch, processed, total_loss / processed)
    if not processed or processed != len(data_loader.dataset):
        raise ValueError("Incomplete B validation set")
    return total_loss / processed, _b_scores(counts.finish())


@torch.inference_mode()
def validate_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
    num_classes: int,
    use_amp: bool = False,
    progress=None,
    amp_dtype: torch.dtype = torch.float16,
) -> tuple[float, dict]:
    if isinstance(loss_function, B10Loss):
        return evaluate_b(model, data_loader, device, use_amp, amp_dtype, loss_function, progress)
    model.eval()
    if isinstance(loss_function, D16Loss):
        return _validate_d16(model, data_loader, loss_function, device, use_amp, progress, amp_dtype)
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
            loss = validation_step(model, images, masks, loss_function, device, metrics,
                                   use_amp, amp_dtype)
            if not np.isfinite(loss):
                raise FloatingPointError(f"Non-finite validation loss at batch {batch_index}")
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
            **{k: val_metrics[k] for k in ("false_safe_rate", "landing_recall", "semantic_miou",
                                          "valid_pixels", "ignored_pixels") if k in val_metrics},
        })

    def save_csv(self, path: Path) -> None:
        if not self.records:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as file:
            fields = list(dict.fromkeys(k for record in self.records for k in record))
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self.records)

    def plot(self, output_dir: Path) -> None:
        if not self.records:
            return
        import matplotlib.pyplot as plt

        output_dir.mkdir(parents=True, exist_ok=True)
        epochs = [record["epoch"] for record in self.records]
        series_metrics = {"pixel_accuracy": "Pixel Accuracy", "mean_iou": "Mean IoU"}
        if "false_safe_rate" in self.records[-1]:
            series_metrics.update(mean_iou="Decision mIoU", semantic_miou="10-class mIoU",
                                  false_safe_rate="False Safe Rate", landing_recall="Landing Recall")
        for filename, title, ylabel, series, scale in (
            ("loss.png", "Training and Validation Loss", "Loss",
             {"train_loss": "Train Loss", "val_loss": "Validation Loss"}, 1),
            ("metrics.png", "Segmentation Metrics", "Percentage (%)", series_metrics, 100),
        ):
            fig, ax = plt.subplots(figsize=(10, 6))
            for field, label in series.items():
                ax.plot(epochs, [r.get(field, np.nan) * scale for r in self.records], label=label)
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
    image: np.ndarray, ground_truth: np.ndarray, prediction: np.ndarray, output_path: Path,
    *, caption="", legend=(),
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(18, 6))
    images = (image, ground_truth, prediction)
    titles = ("Original Image", "Ground Truth", "Prediction")
    for ax, img, title in zip(axes, images, titles):
        ax.imshow(img, interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
    if caption:
        fig.suptitle(caption, fontsize=14, weight="bold")
    if legend:
        handles = [Patch(color=np.asarray(rgb) / 255, label=name) for name, rgb in legend]
        fig.legend(handles=handles, loc="lower center", ncol=min(6, len(handles)), frameon=False)
    fig.tight_layout(rect=(0, .11 if legend else 0, 1, .97 if caption else 1))
    try:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)


class BPreviews:
    """Render B masks, either from a scoring pass or from dedicated Hann inference."""
    classes = ("İnilebilir yüzey", "Canlı", "Araç", "Bisiklet", "Yapı", "Bitki örtüsü",
               "Engel", "Direk", "Su", "Koşullu doğal yüzey")
    colors = SEMANTIC_COLORS
    decisions = ("İnilebilir", "İnilemez", "Koşullu")
    decision_colors = DECISION_COLORS

    @staticmethod
    def select(rows, count):
        # Keep selection independent of model scores. Include a roof and rotate sources.
        buckets = {}
        for index, row in enumerate(rows):
            buckets.setdefault(row["source"], []).append(index)
        for ids in buckets.values():
            ids.sort(key=lambda j: -int(rows[j].get("roof_pixels", 0)))
        selected = []
        while len(selected) < min(count, len(rows)):
            for ids in buckets.values():
                if ids and len(selected) < count:
                    selected.append(ids.pop(0))
        return selected

    def __init__(self, dataset, output, count, epoch):
        self.dataset = dataset
        self.root, self.output, self.epoch = dataset.root, output, epoch
        self.indices = {frame: i for i, frame in enumerate(self.select(dataset.rows, count))}
        self.lut = np.full(256, 255, dtype=np.uint8)
        for group, members in enumerate(GROUPS):
            self.lut[list(members)] = group

    @staticmethod
    def report_links(run):
        lines = ["", "## Eğitim grafikleri", ""]
        for filename, title in (("loss", "Kayıp"), ("metrics", "Metrikler")):
            lines.append(f"![{title}](history/{filename}.png)")
        for split, title in (("validation", "Doğrulama"), ("test", "Test")):
            directory = run / "predictions" / split
            images = sorted(directory.glob("sample_*.png"))
            if images:
                lines.extend(["", f"## {title} örnekleri", ""])
            for image in images:
                other = image.with_name(image.name.replace("sample_", "landing_"))
                lines.extend([f"![10 sınıf]({image.relative_to(run).as_posix()})",
                              f"![İniş kararı]({other.relative_to(run).as_posix()})", ""])
        return lines

    def predict(self, model, device, *, stop=None, progress=None):
        """Re-run just the selected photos with half strides after scoring."""
        for done, frame in enumerate(self.indices, 1):
            if stop is not None and stop.is_set():
                raise InterruptedError()
            bgr, truth = self.dataset.read_frame(frame)
            pred, decision = predict_b_image(
                model, bgr[:, :, ::-1], device, patch_size=self.dataset.size,
                batch_size=self.dataset.batch_size, stop=stop,
            )
            packed = truth.astype(np.int16) * 30 + decision * 10 + pred
            self.write(frame, self.dataset.rows[frame], packed, bgr=bgr, method=" · %50 örtüşme + Hann")
            if progress:
                progress(done, len(self.indices))

    def write(self, frame, row, packed, *, bgr=None, method=""):
        import cv2
        src = self.root / "datasets" / row["photo"]
        if bgr is None:
            bgr = cv2.imread(str(src), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None or bgr.shape[:2] != packed.shape:
            raise ValueError(f"Unexpected source frame: {src}")
        # Downscale only for display. Never interpolate a label or score the thumbnail.
        h, w = packed.shape
        width = min(w, 1200)
        size = (width, max(1, round(width * h / w)))
        rgb = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)[:, :, ::-1]
        thumb = cv2.resize(packed, size, interpolation=cv2.INTER_NEAREST)
        truth, pred, decision = thumb // 30, thumb % 10, (thumb % 30) // 10
        self.output.mkdir(exist_ok=True, parents=True)
        split = {"train": "Eğitim", "validation": "Doğrulama", "test": "Test"}[row["split"]]
        heading = f"{split}  ·  {row['source']}  /  {row['id']}  ·  B  ·  Epoch {self.epoch}{method}"
        for prefix, ref, estimate, labels, colors in (
            ("sample", truth, pred, self.classes, self.colors),
            ("landing", self.lut[truth], decision, self.decisions, self.decision_colors),
        ):
            path = self.output / f"{prefix}_{self.indices[frame]:03d}.png"
            tmp = path.with_suffix(".tmp.png")
            save_comparison(rgb, colorize_mask(ref, colors), colorize_mask(estimate, colors), tmp,
                            caption=heading, legend=[*zip(labels, colors), ("Etiketsiz", (0,0,0))])
            tmp.replace(path)
            logger.info("Prediction saved: %s", path)


@torch.inference_mode()
def save_predictions(
    model: nn.Module,
    dataset: Dataset,
    color_to_id: dict,
    device: torch.device,
    output_dir: Path,
    num_samples: int = 5,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
    *,
    loss_function: nn.Module | None = None,
) -> None:
    model.eval()
    output_dir.mkdir(parents=True, exist_ok=True)
    d16 = isinstance(loss_function, D16Loss)
    palette = build_palette(PALETTE if d16 else color_to_id)
    count = min(num_samples, len(dataset))
    indices = range(count)
    if d16:
        # Adjacent patches often show the same source frame.
        indices = np.linspace(0, len(dataset) - 1, count, dtype=int)
        exact_lut, aux_lut = loss_function.exact_lut.cpu(), loss_function.aux_lut.cpu()
        rough_palette = np.array([[70, 90, 115], [255, 175, 45]], dtype=np.uint8)
    for index, tile_index in enumerate(indices):
        image, mask = dataset[int(tile_index)]
        with torch.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=use_amp and device.type == "cuda"
        ):
            logits = model(image.unsqueeze(0).to(device))
        if d16:
            # Show the independent MESSI target only where it is annotated.
            mask = mask.long()
            rough_truth = aux_lut[mask].numpy()
            if (rough_truth != IGNORE_INDEX).any():
                rough_prediction = (logits[0, -1] > 0).byte().cpu().numpy()
                save_comparison(
                    tensor_to_image(image),
                    colorize_mask(rough_truth, rough_palette),
                    colorize_mask(rough_prediction, rough_palette),
                    output_dir / f"rough_{index:03d}.png",
                )
            logits = logits[:, :-1]
            mask = exact_lut[mask]
        prediction = logits.argmax(dim=1).squeeze(0).cpu().numpy()
        output_path = output_dir / f"sample_{index:03d}.png"
        save_comparison(
            tensor_to_image(image),
            colorize_mask(mask.cpu().numpy(), palette),
            colorize_mask(prediction, palette),
            output_path,
        )
        logger.debug("Prediction saved: %s", output_path)
