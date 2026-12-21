"""Logarithmic class weights from resized training masks before augmentation."""
import numpy as np
import torch


def training_weights(train_samples, num_classes, cap):
    counts = np.zeros(num_classes, dtype=np.int64)
    for _, path in train_samples:
        mask = np.load(path, allow_pickle=False)
        if (mask.ndim != 2 or not mask.size or mask.dtype.kind not in "iu"
                or mask.min() < 0 or mask.max() >= num_classes):
            raise ValueError(f"Invalid class mask: {path}")
        counts += np.bincount(mask.ravel(), minlength=num_classes)
    if not counts.any():
        raise ValueError("No training pixels")

    weights = np.ones(num_classes, dtype=np.float32)
    present = counts > 0
    weights[present] = np.minimum(cap, 1 + np.log10(counts.max() / counts[present]))
    return torch.from_numpy(weights)


def batch_mass(masks, weights):
    """Denominator of weighted mean cross entropy for dense class targets."""
    if weights is None:
        return masks.numel()
    counts = torch.bincount(masks.reshape(-1), minlength=len(weights))
    return (counts * weights).sum().item()
