import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from torch import nn
from torch.utils.data import Dataset

logger = logging.getLogger("segmentation.visualization")


def build_palette(
        color_to_id: dict
) -> np.ndarray:

    palette = np.zeros(
        (len(color_to_id), 3),
        dtype=np.uint8
    )

    for color, class_id in color_to_id.items():

        palette[class_id] = color

    return palette


def colorize_mask(
        class_mask: np.ndarray,
        palette: np.ndarray
) -> np.ndarray:

    return palette[class_mask]


def tensor_to_image(
        image: torch.Tensor
) -> np.ndarray:

    return image.detach().cpu().permute(1, 2, 0).numpy()


def save_comparison(
        image: np.ndarray,
        ground_truth: np.ndarray,
        prediction: np.ndarray,
        output_path: Path
) -> None:

    fig, axes = plt.subplots(
        nrows=1,
        ncols=3,
        figsize=(18, 6)
    )

    images = [
        image,
        ground_truth,
        prediction
    ]

    titles = [
        "Original Image",
        "Ground Truth",
        "Prediction"
    ]

    for ax, img, title in zip(
            axes, images, titles
    ):

        ax.imshow(img, interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


@torch.inference_mode()
def save_predictions(
        model: nn.Module,
        dataset: Dataset,
        color_to_id: dict,
        device: torch.device,
        output_dir: Path,
        num_samples: int = 5,
        use_amp: bool = False
) -> None:

    model.eval()

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    palette = build_palette(color_to_id)

    num_samples = min(num_samples, len(dataset))

    for index in range(num_samples):

        image, mask = dataset[index]

        input_tensor = image.unsqueeze(0).to(device)

        with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp and device.type == "cuda"
        ):

            logits = model(input_tensor)

        prediction = logits.argmax(dim=1)

        prediction = prediction.squeeze(0).cpu().numpy()

        original_image = tensor_to_image(image)

        colored_ground_truth = colorize_mask(
            mask.cpu().numpy(),
            palette
        )

        colored_prediction = colorize_mask(
            prediction,
            palette
        )

        output_path = (
            output_dir / f"sample_{index:03d}.png"
        )

        save_comparison(
            image=original_image,
            ground_truth=colored_ground_truth,
            prediction=colored_prediction,
            output_path=output_path
        )

        logger.debug(f"Prediction saved: {output_path}")