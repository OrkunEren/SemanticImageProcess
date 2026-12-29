"""Synthetic CPU checks for the B roof targets, native evaluation and manual start."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.d10 import B10Loss, GROUPS, LOOKUP, NAMES
from src.d16 import code
from src.evaluation import BPreviews, StitchedCounts, evaluate_b, validate_epoch


def frame(ids):
    return dict(height="1", width=str(len(ids)),
                **{f"c{i}": str(ids.count(i)) for i in (*range(10), 255)})


class BTests(unittest.TestCase):
    def test_full_frame_examples_use_stitched_outputs(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from PIL import Image
        rows = [dict(source="Drone", roof_pixels=0), dict(source="Drone", roof_pixels=4),
                dict(source="MESSI"), dict(source="UAVid")]
        self.assertEqual(BPreviews.select(rows, 3), [1, 2, 3])
        self.assertEqual(BPreviews.select(rows, 0), [])
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "datasets").mkdir()
            Image.new("RGB", (3, 1), (13, 52, 121)).save(root / "datasets/frame.png")
            probs = torch.tensor([[.60, .32, .01, .01, .01, .01, .01, .01, .01, .01],
                                  [.01, .20, .18, .17, .16, .14, .12, .01, .005, .005]])
            z = probs.log()[:, :, None, None].expand(2, 10, 1, 2)
            ds = TensorDataset(z, torch.tensor([[[0, 1]], [[1, 255]]]))
            ds.root, ds.size, ds.xy = root, (1, 2), np.array([[0, 0, 0], [0, 0, 1]])
            for split in ("validation", "test"):
                ds.rows = [dict(frame([0, 1, 255]), photo="frame.png", source="Drone", split=split, id="001")]
                examples = BPreviews(ds, root / "predictions" / split, 5, 2)
                with patch("src.evaluation.save_comparison") as save:
                    save.side_effect = lambda *args, **kw: args[3].touch()
                    _, result = evaluate_b(torch.nn.Identity(), DataLoader(ds), torch.device("cpu"),
                                           False, torch.float32, previews=examples)
                self.assertEqual(result["valid_pixels"], 2)
                self.assertEqual(save.call_count, 2)
                sem, decision = (call.args for call in save.call_args_list)
                np.testing.assert_array_equal(sem[0][0, 0], [13, 52, 121])
                np.testing.assert_array_equal(sem[1][0, 2], [0, 0, 0])
                np.testing.assert_array_equal(sem[2][0, 1], examples.colors[0])
                np.testing.assert_array_equal(decision[2][0, 1], examples.decision_colors[1])
                for prefix in ("landing", "sample"):
                    self.assertTrue((examples.output / f"{prefix}_000.png").is_file())

    def test_only_d09_changed_since_b44(self):
        # Historical native IDs in source order. No weights or data required.
        x = 255
        b44 = np.full(256, x, dtype=np.uint8)
        b44[:24] = [x, 0, 0, 0, 0, 8, 9, 8, 5, 4, 6, 4, 4, 6, 7, 1, 1, 2, 3, 5, 5, x, 6, x]
        b44[32:48] = [x, 3, 4, 6, 6, 1, 7, 9, 4, 0, 6, 0, 5, 2, 0, 8]
        b44[64:72] = [x, 4, 0, 2, 5, 9, 1, 2]
        np.testing.assert_array_equal(np.flatnonzero(LOOKUP != b44), [code("D09")])
        self.assertEqual([LOOKUP[code(k)] for k in ("D09", "M02", "U01")], [0, 4, 4])
        self.assertIn(0, GROUPS[0])
        self.assertIn(4, GROUPS[2])
        self.assertEqual(LOOKUP[255], 255)

    def test_weighted_loss_excludes_ignored_pixels(self):
        weights = torch.linspace(1, 4, 10)
        criterion = B10Loss(weights)
        z = torch.linspace(-2, 2, 40).reshape(1, 10, 1, 4).requires_grad_()
        y = torch.tensor([[[0, 255, 4, 0]]])
        valid = y != 255
        scores, ids = z.movedim(1, -1)[valid], y[valid]
        probs = scores.softmax(1)
        ce = F.cross_entropy(scores, ids, weight=weights)
        dice = []
        for k in (0, 4):
            pos = ids == k
            dice.append(1 - (2 * probs[pos, k].sum() + 1e-6) / (probs[:, k].sum() + pos.sum() + 1e-6))
        expected = .5 * (ce + torch.stack(dice).mean())
        actual = criterion(z, y)
        torch.testing.assert_close(actual, expected)
        grad = torch.autograd.grad(actual, z)[0]
        torch.testing.assert_close(grad, torch.autograd.grad(expected, z)[0])
        self.assertFalse(grad[..., 1].any())
        ignored = criterion(z, torch.full_like(y, 255))
        self.assertEqual(ignored.item(), 0.)
        self.assertFalse(torch.autograd.grad(ignored, z)[0].any())

    def test_stitch_overlapping_edges_and_batch_boundary(self):
        data = SimpleNamespace(size=(1, 2), xy=np.array([[0, 0, 0], [0, 0, 1], [1, 0, 0]]),
                               rows=[frame([0, 1, 9]), frame([255, 4])])
        probs = torch.tensor([[.6, .34, .01, .01, .01, .01, .01, .005, .003, .002],
                              [.01, .20, .18, .17, .16, .14, .12, .01, .005, .005],
                              [1., 1, 1, 1, 7, 1, 1, 1, 1, 5]])
        z = probs.log()[:, :, None, None].expand(3, 10, 1, 2)
        y = torch.tensor([[[0, 1]], [[1, 9]], [[255, 4]]])
        obj = StitchedCounts(data)
        obj.add(z[:1], y[:1])
        with self.assertRaises(ValueError):
            obj.finish()
        obj.add(z[1:], y[1:])
        expected = np.zeros((256, 3, 10), dtype=np.int64)
        # The shared pixel gets class 0 by averaged probability, but class 1
        # by averaged logits. The summed non-landable probability wins.
        expected[0, 0, 0] = expected[1, 1, 0] = expected[9, 1, 1] = 1
        expected[255, 2, 4] = expected[4, 2, 4] = 1
        np.testing.assert_array_equal(obj.finish(), expected)
        data.xy[1, 2] = 0  # Duplicate the first tile and leave the right edge uncovered.
        with self.assertRaises(ValueError):
            StitchedCounts(data).add(z, y)

    def test_final_targets_decision_and_semantic_metrics(self):
        ids = [0] * 10 + [1] * 10 + [9] * 10 + [255]
        pred = [0] * 8 + [1, 9] + [0, 0] + [1] * 6 + [2, 9] + [1] + [9] * 9 + [0]
        z = F.one_hot(torch.tensor(pred), 10).T[None, :, None].float() * 20
        ds = TensorDataset(z, torch.tensor([[ids]]))
        ds.rows, ds.size, ds.xy = [frame(ids)], (1, len(ids)), np.array([[0, 0, 0]])
        updates = []
        loss, s = validate_epoch(torch.nn.Identity(), DataLoader(ds), B10Loss(torch.ones(10)),
                                 torch.device("cpu"), 10, progress=lambda *args: updates.append(args))
        self.assertEqual(updates, [(1, 1, loss)])
        self.assertEqual(s["confusion"], [[8, 1, 1], [2, 7, 1], [0, 1, 9]])
        self.assertEqual((s["valid_pixels"], s["ignored_pixels"]), (30, 1))
        self.assertEqual((s["false_safe_rate"], s["landing_recall"]), (.2, .8))
        self.assertAlmostEqual(s["mean_iou"], 24 / 36)
        self.assertAlmostEqual(s["semantic_miou"], 23 / 48)
        self.assertEqual(len(s["class_iou"]), 10)
        self.assertAlmostEqual(s["class_iou"][1], 6 / 12)
        with self.assertRaises(ValueError):
            validate_epoch(torch.nn.Identity(), DataLoader(ds, shuffle=True), B10Loss(torch.ones(10)),
                           torch.device("cpu"), 10)


class BDashboardTests(unittest.TestCase):
    @patch.dict(os.environ, {"QT_QPA_PLATFORM": "offscreen"})
    def test_b_resume_starts_once_without_click(self):
        from src.dashboard import W, Dashboard

        app = W.QApplication.instance() or W.QApplication([])
        info = dict(names=NAMES, weights=[1.] * 10, patch_size=(500, 750), batch_size=4,
                    epochs=100, learning_rate=.001, train_batches=2, val_batches=1,
                    train_frames=2, val_frames=1, train_samples=8, val_samples=4,
                    resume_run="saved_run")
        calls = []

        def job(report, stop, logs):
            calls.append(1)
            report(start=14, epoch=15, total=100)
            return "Stopped"

        with patch("src.dashboard.monitor", return_value=None):
            window = Dashboard(job, b_info=info)
            self.addCleanup(window.close)
            self.assertTrue(window.active)
            self.assertEqual(window.stop.text(), "Durdur")
            window.worker.join(timeout=5)
            self.assertTrue(window.worker.done.is_set())
            window.tick()
            self.assertEqual(calls, [1])
            self.assertEqual(window.state["epoch"], 15)
            self.assertNotIn("Başlat düğmesine", window.logs.view.toPlainText())
            app.processEvents()

    @patch.dict(os.environ, {"QT_QPA_PLATFORM": "offscreen"})
    def test_b_waits_for_manual_start(self):
        from src.dashboard import C, W, Dashboard

        calls = []

        def job(report, stop, logs):
            calls.append(1)
            report(confusion=[[8, 1, 1], [2, 7, 1], [0, 1, 9]],
                   record=dict(epoch=1, train_time=1., validation_time=1., learning_rate=.001,
                               train_loss=.5, val_loss=.6, mean_iou=2/3, false_safe_rate=.2,
                               landing_recall=.8))
            return "Completed"

        app = W.QApplication.instance() or W.QApplication([])
        info = dict(names=NAMES, weights=[1.] * 10, patch_size=(500, 750), batch_size=4,
                    epochs=1, learning_rate=.001, train_batches=2, val_batches=1,
                    train_frames=2, val_frames=1, train_samples=8, val_samples=4)
        with patch("src.dashboard.monitor", return_value=None):
            window = Dashboard(job, b_info=info)
            self.addCleanup(window.close)
            window.setAttribute(C.Qt.WidgetAttribute.WA_DontShowOnScreen)
            window.show()
            app.processEvents()
            self.assertEqual(window.stop.text(), "Başlat")
            self.assertIsNone(window.worker.ident)
            self.assertFalse(window.timer.isActive())
            self.assertEqual(calls, [])
            window.stop.click()
            window.worker.join(timeout=5)
            self.assertTrue(window.worker.done.is_set())
            window.tick()
            self.assertEqual(calls, [1])
            self.assertEqual(window.state["phase"], "Completed")
            self.assertEqual(window.values["false_safe_rate"].text(), "20.00%")
            self.assertEqual(window.values["landing_recall"].text(), "80.00%")
            self.assertEqual(window.cm.item(1, 0).text(), "20.00%")
