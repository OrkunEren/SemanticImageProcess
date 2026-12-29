"""Per-logit D16 regression tests. Uses no dataset, network, optimizer or checkpoints."""
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from src.d16 import D16Loss, SOURCE_MAP, code


def targets(*labels):
    return torch.tensor([[[code(k) if isinstance(k, str) else k for k in labels]]])


def gradients(losses, logits):
    return [torch.autograd.grad(value, logits, retain_graph=True)[0] for value in losses]


class PixelGradients(unittest.TestCase):
    def setUp(self):
        self.counts = np.ones(256, dtype=np.int64)
        self.loss = D16Loss(self.counts)

    def test_unlabeled(self):
        # No main target and no auxiliary target.
        y = targets("D00", "D23", "M00", "U00", 255)
        x = torch.linspace(-3, 4, 80).view(1, 16, 1, 5).requires_grad_()
        parts = self.loss.components(x, y)
        for value, grad in zip(parts, gradients(parts, x)):
            self.assertEqual(value.item(), 0.)
            self.assertEqual(grad.count_nonzero().item(), 0)
        # M07 is unknown to the main head only. BCE must still train channel 15.
        parts = self.loss.components(x[..., :1], targets("M07"))
        total, ce, dice, bce = gradients(parts, x)
        for k in (1, 2):
            self.assertEqual(parts[k].item(), 0.)
        for g in (ce, dice):
            self.assertEqual(g.count_nonzero().item(), 0)
        self.assertEqual(total[:, :15].count_nonzero().item(), 0)
        self.assertLess(bce[0, 15, 0, 0].item(), 0.)

    def test_grouped_ce(self):
        for label, pair in {"D10": (5, 6), "D19": (4, 11), "D20": (4, 11),
                            "M12": (4, 11), "U05": (1, 4)}.items():
            with self.subTest(label=label):
                x = torch.linspace(-1, 1, 32).view(1, 16, 1, 2).requires_grad_()
                y = targets(label, "D06")
                ce = self.loss.components(x, y)[1]
                p = x[0, :15, 0].softmax(0)
                weight = self.loss.display_weights[3]
                ref = -(.5 * p[list(pair), 0].sum().log() + weight * p[3, 1].log()) / (.5 + weight)
                torch.testing.assert_close(ce, ref)
                g, expected = gradients((ce, ref), x)
                torch.testing.assert_close(g, expected)
                self.assertTrue((g[0, list(pair), 0, 0] < 0).all())
                swap = x.detach().clone()
                swap[:, list(pair), :, 0] = swap[:, list(reversed(pair)), :, 0]
                torch.testing.assert_close(self.loss.components(swap, y)[1], ce)

    def check_dice(self, channel):
        # Both classes have positive support. Masking cannot pass vacuously here.
        y = targets("D05", "D06", "D01", "D00", "M07", 255, "D10", "D19", "D20", "M12", "U05")
        x = torch.zeros(1, 16, 1, y.numel(), requires_grad=True)
        # No native D16 partial contains rock or water. Also test a temporary
        # two-class fixture that actually allows the class under examination.
        with patch.dict(SOURCE_MAP, {"D10": [1, channel]}):
            fixture = D16Loss(self.counts)
        for criterion in (self.loss, fixture):
            dice = criterion.components(x, y)[2]
            g = gradients([dice], x)[0]
            self.assertEqual(g[..., 3:].count_nonzero().item(), 0)
            self.assertLess(g[0, channel, 0, channel - 2].item(), 0.)
            self.assertGreater(g[0, channel, 0, 2].item(), 0.)
            changed = x.detach().clone()
            changed[:, channel, :, 3:] = 30.
            changed.requires_grad_()
            after = criterion.components(changed, y)[2]
            torch.testing.assert_close(after, dice, atol=0., rtol=0.)
            torch.testing.assert_close(gradients([after], changed)[0], g, atol=0., rtol=0.)

    def test_rock_unknown(self):
        self.check_dice(3)

    def test_water_unknown(self):
        self.check_dice(2)

    def test_rock_positive(self):
        x = torch.zeros(1, 16, 1, 3, requires_grad=True)
        y = targets("D06", "D05", "D01")
        values = self.loss.components(x, y)
        grads = gradients(values, x)
        improved = x.detach().clone()
        improved[0, 3, 0, 0] += 1
        better = self.loss.components(improved, y)
        for i in (0, 1, 2):
            self.assertLess(grads[i][0, 3, 0, 0].item(), 0.)
            self.assertLess(better[i].item(), values[i].item())
        self.assertEqual(grads[3].count_nonzero().item(), 0)
        torch.testing.assert_close(grads[0], .5 * grads[1] + .5 * grads[2] + .2 * grads[3])

    def test_auxiliary_unknown(self):
        y = targets("M07", "M12", "M15", "D06", "D10", "U05", "M00", 255)
        x = torch.linspace(-2, 2, y.numel() * 16).view(1, 16, 1, -1).requires_grad_()
        bce = self.loss.components(x, y)[3]
        ref = F.binary_cross_entropy_with_logits(x[0, 15, 0, :3], torch.tensor([1., 0., 0.]),
                                                 pos_weight=self.loss.positive_weight)
        torch.testing.assert_close(bce, ref)
        g, expected = gradients((bce, ref), x)
        torch.testing.assert_close(g, expected)
        self.assertEqual(g[:, :15].count_nonzero().item(), 0)
        self.assertEqual(g[:, 15, :, 3:].count_nonzero().item(), 0)
        self.assertLess(g[0, 15, 0, 0].item(), 0.)
        self.assertTrue((g[0, 15, 0, 1:3] > 0).all())
        changed = x.detach().clone()
        changed[:, 15, :, 3:] = 50.
        torch.testing.assert_close(self.loss.components(changed, y)[3], bce, atol=0., rtol=0.)


if __name__ == "__main__":
    unittest.main()
