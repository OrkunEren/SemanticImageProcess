import torch

from src.training.metrics import SegmentationMetrics


metrics = SegmentationMetrics(
    num_classes=3,
    device=torch.device("cpu")
)

targets = torch.tensor([
    0, 0, 1, 1, 2, 2
])

predictions = torch.tensor([
    0, 1, 1, 1, 0, 2
])

metrics.update(predictions, targets)

results = metrics.compute()

print(results)