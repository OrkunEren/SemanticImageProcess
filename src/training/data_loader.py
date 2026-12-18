from pathlib import Path

from torch.utils.data import DataLoader

from src.training.segmentation_dataset import SegmentationDataset


def build_dataloaders(
        samples: dict[str, list[tuple[Path, Path]]],
        batch_size: int = 2,
        num_workers: int = 0
) -> tuple[DataLoader, DataLoader]:

    train_dataset = SegmentationDataset(
        samples=samples["train"],
        augment=True
    )

    val_dataset = SegmentationDataset(
        samples=samples["validation"],
        augment=False
    )

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        pin_memory=True
    )

    val_loader = DataLoader(
        dataset=val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        pin_memory=True
    )

    return train_loader, val_loader