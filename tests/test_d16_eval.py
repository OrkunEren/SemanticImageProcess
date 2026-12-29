"""Small native frames exercise D16 scoring without a training run."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.d16 import D16Loss, PALETTE, code
from src.evaluation import build_palette, save_predictions, validate_epoch


class Tiles(list):
    def tile_info(self, index):
        # The first two patches overlap by two pixels. The third starts a new frame.
        return [("a", 0, 0, 1, 4), ("a", 0, 1, 1, 4), ("b", 0, 0, 1, 3)][index]


class D16EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.criterion = D16Loss(np.ones(256, dtype=np.int64))
        self.device = torch.device("cpu")
        first = torch.zeros(16, 1, 3)
        first[0, 0, 0] = 6
        # Person wins by probability, while averaging logits would select ground.
        first[7, 0, 1], first[0, 0, 1] = 11, 9
        second = torch.zeros_like(first)
        second[0, 0, 0] = 3
        third = torch.zeros_like(first)
        third[0, 0, 0], third[8, 0, 2] = 5, 5
        third[-1, 0, 1] = 20
        self.tiles = Tiles([
            (first, torch.tensor([[code("D01"), code("D15"), code("D10")]])),
            (second, torch.tensor([[code("D15"), code("D10"), 255]])),
            (third, torch.tensor([[code("M13"), code("M07"), code("M05")]])),
        ])

    def test_native_pixel_metrics_and_loss(self):
        for size in (1, 2, 3):
            loader = DataLoader(self.tiles, batch_size=size)
            loss, result = validate_epoch(torch.nn.Identity(), loader, self.criterion, self.device, 16)
            self.assertEqual(result["pixels"], 4)
            self.assertAlmostEqual(result["pixel_accuracy"], 0.5)
            self.assertAlmostEqual(result["person_recall"], 0.5)
            self.assertEqual(result["person_precision"], 1.0)
            self.assertEqual(result["vehicle_ground"], 1.0)
            self.assertTrue(math.isnan(result["vehicle_precision"]))
            # Dog has a false positive but no label. Rough terrain is separate.
            self.assertEqual(result["class_iou"][8], 0)
            self.assertTrue(math.isnan(result["class_iou"][12]))
            self.assertAlmostEqual(result["mean_iou"], (0.5 + 0.5 + 0) / 3)
            self.assertEqual(result["rough_iou"], 1)
            self.assertEqual(result["class_iou"][15], 1)
            expected = np.mean([self.criterion(x, y).item() for x, y in loader])
            self.assertAlmostEqual(loss, expected)
            self.assertAlmostEqual(loss, 0.5 * result["ce_loss"] + 0.5 * result["dice_loss"]
                                   + 0.2 * result["bce_loss"], places=6)

    def test_refuses_shuffled_or_missing_tiles(self):
        for loader in (DataLoader(self.tiles, shuffle=True), DataLoader(Tiles(self.tiles[:1]))):
            with self.assertRaises(ValueError):
                validate_epoch(torch.nn.Identity(), loader, self.criterion, self.device, 16)

    @patch("src.evaluation.save_comparison")
    def test_auxiliary_logit_cannot_win_semantic_argmax(self, save):
        with TemporaryDirectory() as folder:
            save_predictions(torch.nn.Identity(), self.tiles, PALETTE, self.device,
                             Path(folder), num_samples=2, loss_function=self.criterion)
        images = {c.args[3].name: c.args for c in save.call_args_list}
        self.assertEqual(set(images), {"sample_000.png", "sample_001.png", "rough_001.png"})
        _, truth, prediction, _ = images["sample_001.png"]
        palette = build_palette(PALETTE)
        np.testing.assert_array_equal(truth[0, 0], palette[9])
        np.testing.assert_array_equal(truth[0, 1], [0, 0, 0])
        np.testing.assert_array_equal(prediction[0, 1], palette[0])
