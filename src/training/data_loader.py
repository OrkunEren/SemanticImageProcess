from pathlib import Path
from torch.utils.data import DataLoader

from src.data.mask_encoder import MaskEncoder
from src.training.segmentation_dataset import SegmentationDataset


def build_dataloaders(
        samples: dict[str, list[tuple[Path, Path]]],
        mask_encoder: MaskEncoder,
        batch_size: int = 2,
        image_size: tuple[int, int] = (512, 768),
        num_workers: int = 0
) -> tuple[DataLoader, DataLoader]:

    train_dataset = SegmentationDataset(
        samples=samples["train"],
        mask_encoder=mask_encoder,
        image_size=image_size,
        augment=True
    )

    val_dataset = SegmentationDataset(
        samples=samples["validation"],
        mask_encoder=mask_encoder,
        image_size=image_size,
        augment=False
    )

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    val_loader = DataLoader(
        dataset=val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return train_loader, val_loader