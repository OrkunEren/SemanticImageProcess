"""Run via python -m unittest discover -s tests -p test_workers.py."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from src.training.data_loader import build_dataloaders


class WorkerTests(unittest.TestCase):
    def test_resume_replays_shuffled_augmented_data(self):
        with TemporaryDirectory() as folder:
            pairs = []
            for i in range(8):
                x = Path(folder) / f"x{i}.npy"
                y = Path(folder) / f"y{i}.npy"
                np.save(x, np.arange(144, dtype=np.uint8).reshape(6, 8, 3) + i)
                np.save(y, np.full((6, 8), i, dtype=np.uint8))
                pairs.append((x, y))

            def make_loader(workers):
                train, val = build_dataloaders(
                    {"train": pairs, "validation": pairs}, num_workers=workers
                )
                self.assertEqual(train.persistent_workers, workers > 0)
                self.assertEqual(val.persistent_workers, workers > 0)
                return train

            def read(loader, seed):
                loader.sampler.set_epoch(seed)
                return tuple(torch.cat(parts) for parts in zip(*loader))

            for workers in (0, 2):
                loader = make_loader(workers)
                first = read(loader, 42)
                second = read(loader, 43)
                del loader
                resumed = read(make_loader(workers), 43)
                self.assertFalse(torch.equal(first[0], second[0]))
                for original, restored in zip(second, resumed):
                    self.assertTrue(torch.equal(original, restored))
