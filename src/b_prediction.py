"""Full-resolution inference for B. Training and benchmark grids stay independent."""
import numpy as np
import torch

from .d10 import GROUPS, NAMES
from .data_io import offsets


PATCH_SIZE = (500, 750)


def landing_decision(scores):
    """Sum semantic probability mass per state before choosing the landing decision."""
    p = scores.unbind(-1)
    grouped = [sum((p[c] for c in g[1:]), p[g[0]]) for g in GROUPS]
    return torch.stack(grouped, dim=-1).argmax(-1)


def _windows(size, device):
    # Sample the Hann window at pixel centres to keep both endpoints positive.
    # A border with no neighbour must retain full weight on its outer half.
    t = torch.arange(size, device=device, dtype=torch.float32)
    centre = torch.sin((t + 0.5) * torch.pi / size).square()
    left, right = centre.clone(), centre.clone()
    left[:size // 2] = 1
    right[size // 2:] = 1
    return {(False, False): centre, (True, False): left,
            (False, True): right, (True, True): torch.ones_like(centre)}


@torch.inference_mode()
def predict_b_image(model, rgb, device, *, patch_size=PATCH_SIZE, batch_size=4,
                    use_amp=True, stop=None):
    """Return uint8 semantic and landing masks for one original RGB image.

    Accumulate only a tile-height band. Resolve each row once its last overlapping
    tile has arrived. Half strides give 50% overlap, with a final inward shift for
    non-divisible image sizes. No rescaling, ground truth or augmentation is used.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or not rgb.size:
        raise ValueError("Expected a non-empty H x W x 3 uint8 RGB image")
    h, w = patch_size
    if any(type(n) is not int or n < 2 or n % 2 for n in (h, w)) or type(batch_size) is not int or batch_size < 1:
        raise ValueError("50% overlap requires even patch dimensions and positive batch size")
    height, width = rgb.shape[:2]
    if height < h or width < w:
        rgb = np.pad(rgb, ((0, max(0, h - height)), (0, max(0, w - width)), (0, 0)), mode="edge")
    H, W = rgb.shape[:2]
    ys = offsets(H, h, stride=h // 2)
    xs = offsets(W, w, stride=w // 2)
    wy, wx = _windows(h, device), _windows(w, device)
    windows = {}
    sums = torch.zeros((h, W, len(NAMES)), device=device, dtype=torch.float32)
    semantic = np.empty((H, W), np.uint8)
    decision = np.empty_like(semantic)
    model.eval()
    for y, next_y in zip(ys, [*ys[1:], H]):
        iy = (y == 0, y + h == H)
        for start in range(0, len(xs), batch_size):
            if stop is not None and stop.is_set():
                raise InterruptedError()
            columns = xs[start:start + batch_size]
            tiles = np.stack([rgb[y:y+h, x:x+w] for x in columns])
            images = torch.from_numpy(tiles).to(device, dtype=torch.float32).permute(0, 3, 1, 2)
            images.div_(255.)
            with torch.autocast(device.type, dtype=torch.bfloat16,
                                enabled=use_amp and device.type == "cuda"):
                logits = model(images)
            if logits.shape != (len(columns), len(NAMES), h, w):
                raise ValueError("Unexpected B prediction dimensions")
            probs = logits.softmax(dim=1, dtype=torch.float32).movedim(1, -1)
            for x, p in zip(columns, probs):
                ix = (x == 0, x + w == W)
                if (iy, ix) not in windows:
                    windows[iy, ix] = torch.outer(wy[iy], wx[ix]).unsqueeze(-1)
                sums[:, x:x+w].addcmul_(p, windows[iy, ix])

        n = next_y - y
        band = sums[:n]
        # Normalising by the positive total weight would not change either argmax.
        if not (band.sum(dim=-1) > 0).all():
            raise ValueError("Non-finite prediction or uncovered pixel")
        semantic[y:next_y] = band.argmax(-1).byte().cpu().numpy()
        decision[y:next_y] = landing_decision(band).byte().cpu().numpy()
        if n < h:
            sums[:h-n].copy_(sums[n:].clone())
            sums[h-n:].zero_()
    return semantic[:height, :width], decision[:height, :width]
