"""Run via python -m unittest discover -s tests -p test_workers.py."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from src.dataset import (
    SegmentationDataset, batch_mass, build_dataloaders, build_dataset_cache,
    get_cache_fingerprint, offsets, training_weights,
)


class CacheTests(unittest.TestCase):
    @staticmethod
    def pair(root, name, labels):
        image = root / "images" / (name + ".jpg")
        mask = root / "masks" / (name + ".png")
        for path in (image, mask):
            path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.zeros_like(labels)).save(image)
        Image.fromarray(labels).save(mask)
        return image, mask

    def test_partial_masks_and_base_cache_reuse(self):
        colors = {(0, 0, 0): 0, (0, 255, 0): 1}
        self.assertEqual(offsets(11, 4), [0, 4, 7])
        for patch_mode in (False, True):
            with self.subTest(patch_mode=patch_mode), TemporaryDirectory() as tmp:
                root = Path(tmp)
                size = (4, 4) if patch_mode else (4, 8)
                ext = root / "external_data" / "demo"
                local = self.pair(root, "local", np.zeros((4, 8, 3), dtype=np.uint8))
                labels = np.full((4, 8, 3), (255, 0, 255), dtype=np.uint8)
                ignored = self.pair(ext, "hf_blank", labels)
                labels[0, 0] = (0, 255, 0)
                partial = self.pair(ext, "hf_partial", labels)
                base = {"train": [local], "validation": [], "test": []}
                mixed = {**base, "train": [local, ignored, partial]}

                def cache(samples):
                    return build_dataset_cache(samples, colors, root / "cache", size, patch_mode)

                old = cache(base)
                first = cache(mixed)
                self.assertEqual(first["train"][:-1], old["train"])
                self.assertNotEqual(get_cache_fingerprint(base, colors, size, patch_mode),
                                    get_cache_fingerprint(mixed, colors, size, patch_mode))
                with patch("src.dataset.load_pair", side_effect=AssertionError("cache miss")):
                    self.assertEqual(cache(mixed), first)
                sample = first["train"][-1:]
                expected = torch.tensor([1., 1. + np.log10(32)], dtype=torch.float32)
                weights = training_weights(first["train"], 2, 4.)
                torch.testing.assert_close(weights, expected)
                dataset = SegmentationDataset(sample, augment=True, native_patches=patch_mode)
                for seed in range(10):
                    _, mask = dataset[0, 0, seed]
                    self.assertEqual(tuple(mask.shape), size)
                    self.assertEqual(mask.dtype, torch.long)
                    self.assertEqual(mask.unique().tolist(), [1, 255])
                    valid_pixels = (mask == 1).sum().item()
                    self.assertEqual(batch_mass(mask, None), valid_pixels)
                    self.assertAlmostEqual(batch_mass(mask, weights),
                                           (valid_pixels * weights[1]).item())

                with self.assertRaisesRegex(ValueError, "train"):
                    cache({**base, "validation": [partial]})
                with self.assertRaisesRegex(ValueError, "No usable external"):
                    cache({**base, "train": [local, ignored]})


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
