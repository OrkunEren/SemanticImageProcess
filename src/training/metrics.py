import torch

from torchmetrics.classification import (
    MulticlassJaccardIndex,
    MulticlassConfusionMatrix
)


class SegmentationMetrics:

    def __init__(
            self,
            num_classes: int,
            device: torch.device
    ):

        self._iou = MulticlassJaccardIndex(
            num_classes=num_classes,
            average=None
        ).to(device)

        self._confusion_matrix = MulticlassConfusionMatrix(
            num_classes=num_classes
        ).to(device)

    def reset(self) -> None:

        self._iou.reset()
        self._confusion_matrix.reset()

    @torch.no_grad()
    def update(
            self,
            predictions: torch.Tensor,
            targets: torch.Tensor
    ) -> None:

        self._iou.update(predictions, targets)

        self._confusion_matrix.update(
            predictions,
            targets
        )

    def compute(self) -> dict:

        matrix = self._confusion_matrix.compute()

        class_iou = self._iou.compute()

        valid_classes = (
            matrix.sum(dim=0) + matrix.sum(dim=1)
        ) > 0

        class_iou = class_iou.masked_fill(
            ~valid_classes,
            float("nan")
        )

        mean_iou = torch.nanmean(class_iou)

        pixel_accuracy = (
            matrix.diag().sum() / matrix.sum()
        )

        return {
            "pixel_accuracy": pixel_accuracy.item(),
            "mean_iou": mean_iou.item(),
            "class_iou": class_iou.cpu().tolist()
        }