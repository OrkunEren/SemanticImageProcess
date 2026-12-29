"""Synthetic source masks for D16. No downloads or real dataset required."""
import unittest
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

import train
from src.config import load_config
from src.dataset import build_global_dataloaders
from src.label_pool import load_global, prepare_global
from tests import test_label_pool


class D16DataTests(unittest.TestCase):
    def setUp(self):
        # Reuse the synthetic three-source catalog and palettes from the pool tests.
        self.pool = test_label_pool.PoolTests()
        self.pool.setUp()
        self.addCleanup(self.pool.doCleanups)
        self.config = dict(taxonomy="d16", input_mode="patch", patch_size=[1, 4],
                           patch_sampling=True, class_aware_fraction=0.1, seed=42,
                           batch_size=2, num_workers=0, augmentation=False)

    def loaders(self, samples):
        return build_global_dataloaders(samples, self.config, 23, d16_root=self.pool.root,
                                        priority=(9, 11), focus=(9,))

    def test_native_codes_and_exact_sampling_counts(self):
        self.pool.add("DroneImageDataset", [9, 10, 14, 15])
        self.pool.add("MESSI", [0, 7, 12, 15])
        self.pool.add("UAVid", [0, 4, 6, 255])
        self.pool.add("UAVid", [255, 255, 255, 255, 3, 7], "validation")
        prepare_global(self.pool.root)
        _, samples, _ = load_global(self.pool.root)
        train, val, counts = self.loaders(samples)
        expected = [[9, 10, 14, 15], [32, 39, 44, 47], [64, 68, 70, 255]]
        for i, ids in enumerate(expected):
            self.assertEqual(train.dataset[i][1].tolist(), [ids])
        np.testing.assert_array_equal(counts, np.bincount(np.ravel(expected), minlength=256))
        # Roof and wall both map to global building, but only roof is exact for D16.
        self.assertEqual(train.dataset.tile_counts[0, 7], 2)
        self.assertEqual(train.dataset.focus_counts[0, 7], 1)
        self.assertEqual(train.dataset.focus_counts[1].sum(), 1)
        self.assertEqual(train.dataset.focus_counts[2].sum(), 2)
        self.assertEqual(len(val.dataset), 2)
        self.assertEqual(val.dataset.tile_info(1), (samples["validation"][0][0], 0, 2, 1, 6))
        self.assertEqual(val.dataset[0][1].tolist(), [[255, 255, 255, 255]])
        self.assertEqual(val.dataset[1][1].tolist(), [[255, 255, 67, 71]])

    def test_reviewed_person_exclusion_and_source_integrity(self):
        row = self.pool.add("MESSI", [5, 5, 13, 7], review=True)
        self.pool.add("UAVid", [6, 1, 4, 2], "validation")
        review = self.pool.root / "external_data/example/masks/review.png"
        review.parent.mkdir(parents=True)
        Image.fromarray(np.uint8([[15, 255, 17, 255]])).save(review)
        (self.pool.d / "review_50.csv").write_text(
            f"key,photo,mask,prior_mask\n0,{row['photo']},{row['mask']},../external_data/example/masks/review.png\n")
        prepare_global(self.pool.root)
        _, samples, _ = load_global(self.pool.root)
        train, _, counts = self.loaders(samples)
        self.assertEqual(train.dataset[0][1].tolist(), [[37, 255, 45, 39]])
        self.assertEqual(counts[37], 1)
        with self.assertRaisesRegex(ValueError, "Invalid D16 pair"):
            self.loaders(dict(samples, train=samples["validation"]))
        (self.pool.d / row["mask"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Source mask changed"):
            self.loaders(samples)

    @patch("train.torch.cuda.is_available", return_value=False)
    @patch("train.TrainingHistory.plot")
    def test_resume_d16_keeps_adam_and_history(self, _plot, _cuda):
        root = self.pool.root
        self.pool.add("DroneImageDataset", [1, 15, 17, 3] * 4)
        self.pool.add("MESSI", [5, 7, 11, 13] * 4)
        self.pool.add("UAVid", [1, 2, 6, 7], "validation")
        prepare_global(root)
        settings = load_config()
        cfg = settings["training"]
        cfg.update(self.config)
        cfg.update(epochs=1, dataset_mode="global", model="UNet", base_channels=8,
                   use_amp=False, prediction_samples=0, init_checkpoint=None,
                   resume_checkpoint=None, resume_run=None, class_aware_fraction=0)

        def run_epoch(name):
            run = root / name
            run.mkdir()
            status = train.run_training(settings, root, run, None, None, None)
            self.assertEqual(status, "Completed")
            path = run / "checkpoints/last.pt"
            state = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(len(state["val_metrics"]["class_iou"]), 16)
            self.assertEqual(len(state["records"]), cfg["epochs"])
            steps = {int(v["step"]) for v in state["optimizer_state_dict"]["state"].values()}
            self.assertEqual(steps, {2 * cfg["epochs"]})
            return str(path)

        first = run_epoch("first")
        cfg.update(epochs=2, resume_checkpoint=first)
        run_epoch("second")
