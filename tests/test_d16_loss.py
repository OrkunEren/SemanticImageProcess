"""Small CPU examples for the D16 label space and each objective."""
import math
import unittest

import numpy as np
import torch

from src.d16 import D16Loss, LABELS, PALETTE, SOURCE_MAP, code, verify_taxonomy


class D16LossTests(unittest.TestCase):
    def setUp(self):
        counts = np.zeros(256, dtype=np.int64)
        counts[code("D01")] = 100
        counts[code("D15")] = 9
        counts[code("M05")] = 1
        counts[code("M12")] = 9
        counts[code("M07")] = 1
        self.loss = D16Loss(counts)

    def test_native_sources_and_weights(self):
        native = {f"{source}{i:02d}" for source, size in (("D", 24), ("M", 16), ("U", 8))
                  for i in range(size)}
        self.assertEqual(native - SOURCE_MAP.keys(), {"D00", "D23", "M00", "U00", "M07"})
        self.assertEqual(len({code(k) for k in native}), len(native))
        self.assertEqual((len(LABELS), set(PALETTE.values())), (15, set(range(15))))
        self.assertEqual([self.loss.exact_lut[code(k)].item() for k in ("D15", "M05", "U06")],
                         [7, 7, 7])
        self.assertEqual(self.loss.exact_lut[code("D01")].item(), 0)
        self.assertEqual(self.loss.display_weights[7], 2.0)
        self.assertEqual(self.loss.display_weights[-1], 2.0)
        verify_taxonomy(self.loss.taxonomy)
        with self.assertRaises(ValueError):
            verify_taxonomy(dict(self.loss.taxonomy, labels=list(reversed(LABELS))))

    def test_weighted_ce_dice_and_gradients(self):
        targets = torch.tensor([[[code("D01"), code("D15"), code("D10"), 255]]])
        logits = torch.linspace(-2, 2, 64).reshape(1, 16, 1, 4).requires_grad_()
        total, ce, dice, bce = self.loss.components(logits, targets)
        p = logits[0, :15, 0].softmax(0)
        expected_ce = -(p[0, 0].log() + 2 * p[7, 1].log() + .5 * p[5:7, 2].sum().log()) / 3.5
        # Only paved area and person have positive support. The wall is partial.
        expected_dice = 1 - sum((2*p[c, i] + 1e-6) / (p[c, :2].sum() + 1 + 1e-6)
                                for c, i in [(0, 0), (7, 1)]) / 2
        expected = .5 * expected_ce + .5 * expected_dice
        self.assertEqual(bce.item(), 0.)
        torch.testing.assert_close(ce, expected_ce)
        torch.testing.assert_close(dice, expected_dice)
        torch.testing.assert_close(total, expected)
        torch.testing.assert_close(torch.autograd.grad(total, logits)[0],
                                   torch.autograd.grad(expected, logits)[0])

    def test_rough_terrain_is_messi_only(self):
        targets = torch.tensor([[[39, code("M12"), code("D01"), code("U06"), 32, 255]]])
        logits = torch.zeros(1, 16, 1, 6, requires_grad=True)
        total, ce, dice, bce = self.loss.components(logits, targets)
        self.assertEqual(self.loss.aux_lut[targets].flatten().tolist(), [1, 0, 255, 255, 255, 255])
        self.assertEqual(self.loss.exact_lut[targets].flatten().tolist(), [255, 255, 0, 7, 255, 255])
        self.assertAlmostEqual(bce.item(), 1.5 * math.log(2), places=6)
        torch.testing.assert_close(total, .5 * ce + .5 * dice + .2 * bce)
        total.backward()
        torch.testing.assert_close(logits.grad[0, 15, 0], torch.tensor([-.1, .05, 0., 0., 0., 0.]))
        self.assertEqual(logits.grad[0, :15, 0, 0].abs().sum().item(), 0.)

    def test_bfloat16_and_ignored_batch(self):
        logits = torch.linspace(-100, 100, 80, dtype=torch.bfloat16).reshape(1, 16, 1, 5)
        logits.requires_grad_()
        targets = torch.tensor([[[0, 23, 32, 64, 255]]], dtype=torch.uint8)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            values = self.loss.components(logits, targets)
        for value in values:
            self.assertEqual(value.dtype, torch.float32)
            self.assertEqual(value.item(), 0.)
        values[0].backward()
        self.assertEqual(logits.grad.count_nonzero().item(), 0)
        only_partial = torch.full_like(targets, code("U05"))
        total, ce, dice, bce = self.loss.components(logits, only_partial)
        self.assertEqual((dice.item(), bce.item()), (0., 0.))
        self.assertTrue(torch.isfinite(total))
        torch.testing.assert_close(total, .5 * ce)
