"""Predict native B masks from local image files with 50% overlap and Hann stitching."""
import argparse
from datetime import datetime
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from src import PROJECT_ROOT, d10
from src.b_prediction import PATCH_SIZE, predict_b_image
from src.model import build_model


DEFAULT_CHECKPOINT = PROJECT_ROOT / "outputs/checkpoints/B49_FT09.pt"


def predict_files(checkpoint=DEFAULT_CHECKPOINT, images=(), output=None, *, device, batch_size=4):
    """Write single-channel IDs and colour previews. Never overwrite an earlier job."""
    if not images or batch_size <= 0:
        raise ValueError("Supply at least one image and a positive batch size")
    if len({path.stem.casefold() for path in images}) != len(images):
        raise ValueError("Use distinct image stems for each prediction job")
    for path in images:
        if not path.is_file():
            raise FileNotFoundError(path)
    model = build_model("UNet", len(d10.NAMES), 32)
    epoch = d10.initial_weights(checkpoint, model)
    print(f"Model: {checkpoint.name} (epoch {epoch})", flush=True)
    model.to(device=device, memory_format=torch.channels_last)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if output is None:
        output = PROJECT_ROOT / "outputs/predictions" / datetime.now().strftime("%Y%m%d_%H%M%S_%f_hann")
    output.mkdir(parents=True, exist_ok=False)
    for name in ("semantic", "decision", "preview"):
        (output / name).mkdir()
    metadata = dict(checkpoint=str(checkpoint), epoch=epoch, patch_size=PATCH_SIZE,
                    stride=[n // 2 for n in PATCH_SIZE], window="Hann", classes=d10.NAMES, states=d10.STATES,
                    device=device.type, precision="bf16" if amp else "fp32", images=[])
    for i, path in enumerate(images, 1):
        pixels = np.fromfile(path, dtype=np.uint8)
        bgr = cv2.imdecode(pixels, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None:
            raise ValueError(f"Unreadable image: {path}")
        sem, landing = predict_b_image(model, bgr[:, :, ::-1], device,
                                       use_amp=amp, batch_size=batch_size)
        for name, ids, palette in (("semantic", sem, d10.SEMANTIC_COLORS),
                                   ("decision", landing, d10.DECISION_COLORS)):
            image = Image.fromarray(ids)
            image.save(output / name / f"{path.stem}.png")
            image.putpalette(palette.tobytes())
            image.save(output / "preview" / f"{path.stem}_{name}.png")
        metadata["images"].append(dict(photo=str(path), height=sem.shape[0], width=sem.shape[1]))
        print(f"{i}/{len(images)}  {path.name}", flush=True)
    (output / "prediction.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved predictions: {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
                        help=f"B U-Net checkpoint override (default: {DEFAULT_CHECKPOINT.name})")
    parser.add_argument("images", type=Path, nargs="+", help="One or more local image paths")
    parser.add_argument("--output", type=Path, help="New directory for this prediction job")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--cpu", action="store_true", help="Use FP32 on the CPU")
    args = parser.parse_args(argv)
    device = torch.device("cuda" if not args.cpu and torch.cuda.is_available() else "cpu")
    predict_files(args.checkpoint, args.images, args.output, device=device, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
