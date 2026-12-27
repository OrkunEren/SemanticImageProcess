"""CPU-only checks for mixed broad and fine semantic labels."""
import unittest

import torch

from src.data_io import IGNORE_INDEX
from src.evaluation import GroupedCrossEntropy, validate_epoch


class PartialLabelTests(unittest.TestCase):
    def setUp(self):
        self.weights = torch.tensor([1., 2., 3., 4.])
        self.loss = GroupedCrossEntropy(self.weights, {3: (1, 2)})

    def test_weighted_probability_and_gradient(self):
        # Class 3 is building. Its children 1 and 2 are roof and wall.
        logits = torch.tensor([[[[0., 1., 4.]], [[2., 2., 0.]],
                                [[1., 1., 7.]], [[0., 0., 3.]]]], requires_grad=True)
        targets = torch.tensor([[[3, 1, IGNORE_INDEX]]])
        actual = self.loss(logits, targets)
        probabilities = logits.softmax(1)
        broad = -probabilities[0, 1:, 0, 0].sum().log()
        fine = -probabilities[0, 1, 0, 1].log()
        expected = (4 * broad + 2 * fine) / 6
        torch.testing.assert_close(actual, expected)
        grad, = torch.autograd.grad(actual, logits)
        reference, = torch.autograd.grad(expected, logits)
        torch.testing.assert_close(grad, reference)
        self.assertLess(grad[0, 2, 0, 0], 0)  # Wall is compatible with building.
        self.assertGreater(grad[0, 2, 0, 1], 0)  # Wall is wrong for roof.
        self.assertEqual(grad[..., 2].abs().sum().item(), 0)

    def test_fine_labels_match_standard_cross_entropy(self):
        logits = torch.arange(24, dtype=torch.float32).reshape(2, 4, 1, 3) / 5
        targets = torch.tensor([[[0, 1, 2]], [[2, 0, IGNORE_INDEX]]])
        reference = torch.nn.functional.cross_entropy(
            logits, targets, weight=self.weights, ignore_index=IGNORE_INDEX
        )
        torch.testing.assert_close(self.loss(logits, targets), reference)

    def test_ignored_batch_and_half_precision_extremes(self):
        logits = torch.tensor([[[[60000.]], [[-60000.]], [[-60000.]], [[-60000.]]]],
                              dtype=torch.float16, requires_grad=True)
        loss = self.loss(logits, torch.tensor([[[3]]]))
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(torch.autograd.grad(loss, logits)[0]).all())
        ignored = self.loss(logits, torch.tensor([[[IGNORE_INDEX]]]))
        self.assertEqual(ignored.item(), 0)
        ignored.backward()
        self.assertEqual(logits.grad.abs().sum().item(), 0)

    def test_validation_credits_only_compatible_coarse_pixels(self):
        classes = torch.tensor([[[1, 3, 2, 0, 1, 2]]])
        targets = torch.tensor([[[3, 1, 1, 3, 1, IGNORE_INDEX]]])
        mapped = self.loss.metric_predictions(classes, targets)
        self.assertEqual(mapped.tolist(), [[[3, 3, 2, 0, 1, 2]]])
        logits = torch.nn.functional.one_hot(classes, 4).movedim(-1, 1).float()
        batches = [(logits[..., :1], targets[..., :1]), (logits[..., 1:], targets[..., 1:])]
        args = torch.nn.Identity(), batches
        loss, metrics = validate_epoch(*args, self.loss, torch.device("cpu"), 4)
        self.assertAlmostEqual(loss, self.loss(logits, targets).item(), places=6)
        self.assertAlmostEqual(metrics["pixel_accuracy"], 2 / 5)
        self.assertAlmostEqual(metrics["class_iou"][3], 1 / 3)
        ordinary = torch.nn.CrossEntropyLoss(weight=self.weights, ignore_index=IGNORE_INDEX)
        _, baseline = validate_epoch(*args, ordinary, torch.device("cpu"), 4)
        self.assertAlmostEqual(baseline["pixel_accuracy"], 1 / 5)

    def test_duplicate_or_unknown_members_are_rejected(self):
        for group in ({3: (3,)}, {3: (0, 0)}, {3: (5,)}, {-1: (0,)}):
            with self.subTest(group=group), self.assertRaises(ValueError):
                GroupedCrossEntropy(self.weights, group)
