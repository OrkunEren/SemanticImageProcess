from pathlib import Path

import torch
from torch.utils.data import DataLoader, RandomSampler

from src.training.segmentation_dataset import SegmentationDataset


class EpochSampler(RandomSampler):
    """Pass the epoch seed with indices, including to already running workers."""

    def set_epoch(self, seed):
        self.seed = seed % (2**32)

    def __iter__(self):
        # Match the previous fresh iterator: DataLoader draws a base seed,
        # then RandomSampler draws its permutation seed.
        rng = torch.Generator().manual_seed(self.seed)
        base = torch.empty((), dtype=torch.int64).random_(generator=rng).item()
        shuffle = torch.empty((), dtype=torch.int64).random_(generator=rng).item()
        self.generator = torch.Generator().manual_seed(shuffle)
        for index in super().__iter__():
            yield index, base, self.seed


def build_dataloaders(
        samples: dict[str, list[tuple[Path, Path]]],
        batch_size: int = 2,
        num_workers: int = 0,
        augment: bool = True
) -> tuple[DataLoader, DataLoader]:

    train_dataset = SegmentationDataset(
        samples=samples["train"],
        augment=augment
    )

    val_dataset = SegmentationDataset(
        samples=samples["validation"],
        augment=False
    )

    sampler = EpochSampler(train_dataset)
    sampler.set_epoch(torch.initial_seed())
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        generator=torch.Generator(),
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        pin_memory=True
    )

    val_loader = DataLoader(
        dataset=val_dataset,
        batch_size=batch_size,
        shuffle=False,
        generator=torch.Generator(),
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        pin_memory=True
    )

    return train_loader, val_loader