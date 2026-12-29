"""Offline tests for global-ID image pairs. No model, training or network."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
import torch

from src.dataset import build_global_dataloaders, offsets


class GlobalDatasetTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = dict(input_mode="patch", patch_size=[4, 6], image_size=[2, 3],
                           batch_size=3, num_workers=0, augmentation=False, class_weight_cap=4.0)
        self.samples = {"train": [], "validation": [],
                        "test": [(self.root / "must_not_open.jpg", self.root / "missing.png")]}
        self.samples["validation"].append(self.pair("v", np.full((4, 6), 2, np.uint8)))

    def pair(self, name, ids):
        image, mask = self.root / f"{name}.png", self.root / f"{name}_ids.png"
        rgb = np.zeros((*ids.shape[:2], 3), np.uint8)
        rgb[..., 0] = np.arange(ids.shape[1])
        rgb[..., 2] = 180
        Image.fromarray(rgb).save(image)
        Image.fromarray(ids).save(mask)
        return image, mask

    def loaders(self):
        return build_global_dataloaders(self.samples, self.config, 3)

    def test_uncertain_labels_do_not_become_background(self):
        ids = np.array([[0, 1, 2, 2, 255, 0]] * 4, dtype=np.uint8)
        self.samples["train"] = [self.pair("x", ids)]
        train, _, weights = build_global_dataloaders(self.samples, self.config, 3, ignored=(0, 1))
        self.assertEqual(train.dataset.counts.tolist(), [0, 0, 8])
        self.assertEqual(train.dataset[0][1][0].tolist(), [255, 255, 2, 2, 255, 255])
        self.assertEqual(weights.tolist(), [1., 1., 1.])

    def test_patch_offsets_weights_and_lazy_decode(self):
        ids = np.zeros((7, 16), np.uint8)
        ids[0, 0] = 1
        ids[:, 10:] = 255
        self.samples["train"] = [self.pair("a", ids), self.pair("b", np.full_like(ids, 255))]
        expected = [(y, x) for y in offsets(7, 4) for x in offsets(16, 6) if x != 10]
        with patch("src.dataset.cv2.imread", wraps=cv2.imread) as read:
            train, validation, weights = self.loaders()
            read.assert_not_called()
            self.assertEqual(len(train.dataset), 4)
            for i, (y, x) in enumerate(expected):
                rgb, target = train.dataset[i]
                self.assertEqual(target.dtype, torch.long)
                np.testing.assert_array_equal(target.numpy(), ids[y:y+4, x:x+6])
                self.assertAlmostEqual(rgb[0, 0, 0].item(), x / 255)
                self.assertAlmostEqual(rgb[2, 0, 0].item(), 180 / 255)
            self.assertEqual(read.call_count, 1)
        self.assertEqual(len(validation.dataset), 1)
        expected_weights = torch.tensor([1., 1. + np.log10(79), 1.], dtype=torch.float32)
        torch.testing.assert_close(weights, expected_weights)
        self.assertEqual(list(self.root.rglob("*.npy")), [])

    def test_resize_uses_nearest_and_skips_empty(self):
        self.config["input_mode"] = "resize"
        ids = np.asarray([[0, 1, 2, 0, 255, 1]] * 4, np.uint8)
        empty = np.full_like(ids, 255)
        empty[-1, -1] = 2
        self.samples["train"] = [self.pair("a", ids), self.pair("b", empty)]
        train, _, weights = self.loaders()
        self.assertEqual(len(train.dataset), 1)
        rgb, target = train.dataset[0]
        self.assertEqual(tuple(rgb.shape), (3, 2, 3))
        np.testing.assert_array_equal(target.numpy(), ids[::2, ::2])
        torch.testing.assert_close(weights, torch.ones(3))

    def test_reject_unknown_even_before_resize_and_non_global_png(self):
        self.config["input_mode"] = "resize"
        ids = np.zeros((4, 6), np.uint8)
        ids[-1, -1] = 3
        self.samples["train"] = [self.pair("a", ids)]
        with self.assertRaisesRegex(ValueError, "Unknown global"):
            self.loaders()
        self.samples["train"] = [self.pair("b", np.zeros((4, 6, 3), np.uint8))]
        with self.assertRaisesRegex(ValueError, "single-channel"):
            self.loaders()
        image, mask = self.pair("c", np.zeros((4, 6), np.uint8))
        Image.new("L", (5, 4)).save(mask)
        self.samples["train"] = [(image, mask)]
        with self.assertRaisesRegex(ValueError, "size mismatch"):
            self.loaders()

    def test_no_usable_validation_data(self):
        self.samples["train"] = [self.pair("a", np.zeros((4, 6), np.uint8))]
        self.samples["validation"] = [self.pair("void", np.full((4, 6), 255, np.uint8))]
        with self.assertRaisesRegex(ValueError, "validation"):
            self.loaders()

    def test_shuffling_worker_locality_and_resume(self):
        self.config.update(augmentation=True, batch_size=3)
        self.samples["train"] = [self.pair(str(i), np.full((8, 24), i % 3, np.uint8))
                                 for i in range(4)]
        for workers in (0, 2):
            self.config["num_workers"] = workers
            train, _, _ = self.loaders()
            train.sampler.set_epoch(89)
            order = [idx for idx, _, _ in train.sampler]
            self.assertEqual(sorted(order), list(range(32)))
            if workers:
                # Each worker receives complete batches from contiguous ranges of tiles.
                for first in (0, 3):
                    worker = [i // 8 for offset in range(first, 30, 6)
                              for i in order[offset:offset + 3]]
                    self.assertLessEqual(sum(a != b for a, b in zip(worker, worker[1:])), 2)
            expected = tuple(torch.cat(blocks) for blocks in zip(*train))
            train.sampler.set_epoch(90)
            self.assertNotEqual([idx for idx, _, _ in train.sampler], order)
            del train
            resumed, _, _ = self.loaders()
            resumed.sampler.set_epoch(89)
            actual = tuple(torch.cat(blocks) for blocks in zip(*resumed))
            for a, b in zip(expected, actual):
                self.assertTrue(torch.equal(a, b))
            del resumed

    def test_sampling_complements_and_diverse_batches(self):
        self.config.update(patch_sampling=True, seed=42, batch_size=4)
        ids = np.zeros((8, 24), np.uint8)
        ids[:4, :12], ids[:4, 12:] = 1, 2
        self.samples["train"] = [self.pair(str(i), ids) for i in range(8)]
        train, _, _ = self.loaders()
        self.assertEqual(len(train.dataset), 64)
        for seed in (42, 44):
            cycle = []
            for epoch in (seed, seed + 1):
                train.sampler.set_epoch(epoch)
                order = [i for i, _, _ in train.sampler]
                self.assertEqual((len(order), len(train.sampler), len(train)), (32, 32, 8))
                frames = [train.dataset._samples[i][0] for i in order]
                self.assertCountEqual(frames, [p for p, _ in self.samples["train"]] * 4)
                for start in range(0, len(order), 4):
                    self.assertEqual(len(set(frames[start:start + 4])), 4)
                targets = torch.cat([y for _, y in train])
                self.assertEqual(set(targets.unique().tolist()), {0, 1, 2})
                cycle.extend(order)
            self.assertEqual(sorted(cycle), list(range(64)))

    def test_sampling_resume_preserves_validation_and_weights(self):
        self.config.update(seed=42, batch_size=4, patch_sampling=False)
        self.samples["train"] = [self.pair(str(i), np.full((8, 24), i % 3, np.uint8))
                                 for i in range(8)]
        self.samples["validation"].append(self.pair("val", np.zeros((8, 24), np.uint8)))
        full, reference, weights = self.loaders()
        self.assertEqual(len(full.sampler), 64)
        self.config["patch_sampling"] = True
        train, val, sampled_weights = self.loaders()
        torch.testing.assert_close(weights, sampled_weights)
        self.assertEqual(len(val.sampler), 9)
        for batch, expected in zip(val, reference, strict=True):
            torch.testing.assert_close(batch, expected)
        train.sampler.set_epoch(42)
        self.assertEqual(len(list(train.sampler)), 32)
        train.sampler.set_epoch(43)
        expected = list(train.sampler)
        self.assertEqual(list(train.sampler), expected)
        resumed, _, _ = self.loaders()
        resumed.sampler.set_epoch(43)
        self.assertEqual(list(resumed.sampler), expected)

    def test_class_aware_sampling_budget_coverage_and_resume(self):
        self.config.update(seed=42, batch_size=4, patch_sampling=True)
        for i in range(12):
            ids = np.zeros((8, 24), np.uint8)
            ids[:4, :6], ids[:4, 6:12] = 1, 2
            self.samples["train"].append(self.pair(str(i), ids))
        baseline, reference, weights = self.loaders()
        self.config["class_aware_fraction"] = 0.2

        def loaders():
            return build_global_dataloaders(self.samples, self.config, 3, focus=(1, 2))

        train, validation, sampled_weights = loaders()
        torch.testing.assert_close(sampled_weights, weights)
        for actual, expected in zip(validation, reference, strict=True):
            torch.testing.assert_close(actual, expected)
        present = train.dataset.tile_counts[:, 1:] > 0
        seen = set()
        for seed in range(42, 46):
            baseline.sampler.set_epoch(seed)
            original = {i for i, _, _ in baseline.sampler}
            train.sampler.set_epoch(seed)
            order = list(train.sampler)
            chosen = {i for i, _, _ in order}
            self.assertEqual((len(order), len(chosen), len(train)), (48, 48, 12))
            self.assertLessEqual(len(chosen - original), int(0.2 * len(order)))
            self.assertFalse(present[list(original - chosen)].any())
            self.assertTrue(present[list(chosen - original)].any(axis=1).all())
            seen.update(chosen)
            if seed == 42:
                first = chosen
            if seed == 43:
                self.assertTrue(present[list(first & chosen)].any(axis=0).all())
        self.assertEqual(seen, set(range(96)))
        resumed, _, _ = loaders()
        resumed.sampler.set_epoch(45)
        self.assertEqual(list(resumed.sampler), order)

    def test_class_aware_sampling_without_candidates_or_replacements(self):
        self.config.update(seed=42, patch_sampling=True, class_aware_fraction=0.2)
        for label, width in [(0, 72), (1, 72), (1, 6)]:
            with self.subTest(label=label, width=width):
                ids = np.full((4, width), label, np.uint8)
                self.samples["train"] = [self.pair("a", ids)]
                train, _, _ = build_global_dataloaders(self.samples, self.config, 3, focus=(1, 2))
                cycle = []
                for seed in (42, 43):
                    train.sampler.set_epoch(seed)
                    cycle.extend(i for i, _, _ in train.sampler)
                self.assertCountEqual(cycle, range(12) if width == 72 else [0, 0])

    def test_sampling_odd_groups_exclude_void_tiles(self):
        self.config.update(patch_sampling=True, seed=42)
        ids = np.zeros((4, 24), np.uint8)
        ids[:, 6:12] = 255
        self.samples["train"] = [self.pair(str(i), ids) for i in range(3)]
        train, _, _ = self.loaders()
        self.assertEqual(len(train.dataset), 9)
        cycle = []
        for seed in (42, 43):
            train.sampler.set_epoch(seed)
            order = [i for i, _, _ in train.sampler]
            self.assertEqual(len(train.sampler), len(order))
            self.assertEqual(len(train), (len(order) + 2) // 3)
            frames = [train.dataset._samples[i][0] for i in order]
            for image, _ in self.samples["train"]:
                self.assertIn(frames.count(image), (1, 2))
            cycle.extend(order)
        self.assertEqual(sorted(cycle), list(range(9)))
