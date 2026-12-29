"""D16 uses 15 mutually exclusive classes and one independent rough-terrain logit."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data_io import IGNORE_INDEX, NATIVE_OFFSETS, code, weights_from_counts

# Keep the original D16 import path for code that reads native label ranges.
OFFSETS = NATIVE_OFFSETS

# Row order defines the output channel. Each native ID here has an exact target.
_CLASSES = (
    ("paved/transport/walking", (128, 64, 128), ("D01", "M11", "M14", "U02")),
    ("natural ground",          (0, 102, 0),    ("D02", "D03", "D04", "M09")),
    ("water/pool",              (28, 42, 168),  ("D05", "D07", "M15")),
    ("rock",                    (48, 41, 30),   ("D06",)),
    ("other plants",            (107, 142, 35), ("D08",)),
    ("structure",               (240, 138, 32), ("D09", "D11", "D12", "M02", "M08", "M10", "U01")),
    ("barrier",                 (211, 159, 195), ("D13", "M03")),
    ("person",                  (255, 22, 96),  ("D15", "M05", "U06")),
    ("dog",                     (102, 51, 0),   ("D16",)),
    ("vehicle",                 (91, 75, 211),  ("D17", "M13", "U03", "U07")),
    ("small vehicle",           (249, 190, 75), ("D18", "M01")),
    ("tree",                    (51, 51, 0),    ("U04",)),
    ("marker",                  (112, 150, 146), ("D21",)),
    ("other obstacle",          (2, 135, 115),  ("D22", "M04")),
    ("pole",                    (233, 209, 255), ("D14", "M06")),
)
LABELS = tuple(name for name, _, _ in _CLASSES)
PALETTE = {rgb: i for i, (_, rgb, _) in enumerate(_CLASSES)}
SOURCE_MAP = {key: [i] for i, (_, _, keys) in enumerate(_CLASSES) for key in keys}
SOURCE_MAP.update({
    "D10": [5, 6],  # A wall can be a structure or a barrier.
    "D19": [4, 11], "D20": [4, 11], "M12": [4, 11],  # Vegetation or tree.
    "U05": [1, 4],  # Natural ground or other plants.
})
LOSS_CONFIG = {
    "grouped_ce": 0.5, "exact_only_dice": 0.5, "auxiliary_bce": 0.2,
    "partial_ce_weight": 0.5, "dice_smoothing": 1e-6, "active_classes_only": True,
}
_TAXONOMY = {
    "labels": list(LABELS), "extra": ["M07"], "source_map": SOURCE_MAP,
    # Projection retained for compatibility with the original D16 checkpoints.
    "project": [0, 1, 2, 3, 4, 5, 6, 7, 12, 8, 9, 4, 13, 10, 6],
}


def verify_taxonomy(taxonomy: dict) -> None:
    """Check channel semantics independently of the training split's class weights."""
    if not isinstance(taxonomy, dict) or any(taxonomy.get(k) != v for k, v in _TAXONOMY.items()):
        raise ValueError("Checkpoint uses a different D16 taxonomy")


def _training_weights(counts, cap):
    counts = np.asarray(counts, dtype=np.int64)
    if counts.shape != (256,) or (counts < 0).any():
        raise ValueError("Expected a 256-bin histogram of training pixels")
    exact = np.array([sum(counts[code(key)] for key in keys) for _, _, keys in _CLASSES])
    weights = torch.from_numpy(weights_from_counts(exact, cap)) if exact.any() else torch.ones(len(LABELS))

    # Only MESSI provides supervision for the binary rough-terrain task.
    positives = counts[code("M07")]
    negatives = counts[code("M01"):code("M15") + 1].sum() - positives
    positive_weight = 1.0
    if positives and negatives:
        ratio_weight = 1 + np.log10(negatives / positives)
        if ratio_weight > 0:
            positive_weight = min(cap, ratio_weight)
    return weights, torch.tensor([positive_weight], dtype=torch.float32)


def _dice(log_probs, target):
    """Mask uncertain pixels from both sums and average only over present classes."""
    valid = target != IGNORE_INDEX
    indices = target.masked_fill(~valid, 0).unsqueeze(1)
    mask = valid.unsqueeze(1).float()
    truth = torch.zeros_like(log_probs).scatter_(1, indices, mask)
    probabilities = log_probs.exp() * mask
    axes = (0, 2, 3)  # Reduce batch and spatial axes, keeping one score per class.
    support = truth.sum(axes)
    active = support > 0
    intersection = (probabilities * truth).sum(axes)
    smooth = LOSS_CONFIG["dice_smoothing"]
    score = (2 * intersection + smooth) / (probabilities.sum(axes) + support + smooth)
    return ((1 - score) * active).sum() / active.sum().clamp_min(1)


class D16Loss(nn.Module):
    """Convert source-coded masks through lookup tables built once per run."""

    def __init__(self, counts, cap=4.0):
        super().__init__()
        weights, positive_weight = _training_weights(counts, cap)
        self.display_weights = weights.tolist() + positive_weight.tolist()
        self.taxonomy = deepcopy(_TAXONOMY)
        self.taxonomy.update(weights=weights.tolist(), aux_pos_weights=positive_weight.tolist())

        exact = torch.full((256,), IGNORE_INDEX, dtype=torch.long)
        auxiliary = torch.full_like(exact, IGNORE_INDEX)
        auxiliary[code("M01"):code("M15") + 1] = 0
        auxiliary[code("M07")] = 1
        first = torch.zeros_like(exact)
        second = torch.zeros_like(exact)
        partial = torch.zeros(256, dtype=torch.bool)
        mass = torch.zeros(256, dtype=torch.float32)
        for label, members in SOURCE_MAP.items():
            source = code(label)
            first[source] = members[0]
            if len(members) == 1:
                exact[source] = members[0]
                mass[source] = weights[members[0]]
            else:
                second[source] = members[1]
                partial[source] = True
                mass[source] = LOSS_CONFIG["partial_ce_weight"]
        self.register_buffer("first", first)
        self.register_buffer("second", second)
        self.register_buffer("partial", partial)
        self.register_buffer("mass", mass)
        self.register_buffer("exact_lut", exact)
        self.register_buffer("aux_lut", auxiliary)
        self.register_buffer("positive_weight", positive_weight)

    def _grouped_ce(self, log_probs, targets):
        first = log_probs.gather(1, self.first[targets].unsqueeze(1)).squeeze(1)
        second = log_probs.gather(1, self.second[targets].unsqueeze(1)).squeeze(1)
        # Sum probabilities of compatible classes in log space.
        correct = torch.where(self.partial[targets], torch.logaddexp(first, second), first)
        mass = self.mass[targets]
        return -(correct * mass).sum() / mass.sum().clamp_min(1e-20)

    def _auxiliary_bce(self, logits, targets):
        truth = self.aux_lut[targets]
        valid = truth != IGNORE_INDEX
        loss = F.binary_cross_entropy_with_logits(
            logits, (truth == 1).float(), pos_weight=self.positive_weight, reduction="none")
        return (loss * valid).sum() / valid.sum().clamp_min(1)

    def components(self, logits, targets):
        """Return total, grouped CE, exact Dice and auxiliary BCE as FP32 scalars."""
        if logits.ndim != 4 or logits.shape[1] != len(LABELS) + 1:
            raise ValueError("D16 expects 15 semantic logits and one auxiliary logit")
        with torch.autocast(logits.device.type, enabled=False):
            targets = targets.long()
            log_probs = F.log_softmax(logits[:, :-1].float(), dim=1)
            ce = self._grouped_ce(log_probs, targets)
            dice = _dice(log_probs, self.exact_lut[targets])
            bce = self._auxiliary_bce(logits[:, -1].float(), targets)
            total = (LOSS_CONFIG["grouped_ce"] * ce + LOSS_CONFIG["exact_only_dice"] * dice
                     + LOSS_CONFIG["auxiliary_bce"] * bce)
            return total, ce, dice, bce

    def forward(self, logits, targets):
        return self.components(logits, targets)[0]
