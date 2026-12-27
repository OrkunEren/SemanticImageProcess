"""Exercise the desktop event bridge with no dataset, model or GPU required."""
import logging
import time
import unittest

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from src.dashboard import Dashboard, TrainingWorker


class TrainingWorkerTests(unittest.TestCase):
    def test_batch_progress_is_coalesced_but_history_survives(self):
        worker = TrainingWorker(None)
        worker.publish(history=[{"epoch": 1}], phase="Training")
        worker.publish(batch=1)
        worker.publish(batch=2, record={"epoch": 2})
        changes, records = worker.drain(0)
        self.assertEqual(changes, {"phase": "Training", "batch": 2})
        self.assertEqual(records, [{"epoch": 1}, {"epoch": 2}])
        self.assertEqual(worker.drain(2), ({}, []))
        worker.publish(record={"epoch": 3}, phase="Stopped")
        self.assertEqual(worker.drain(2), ({"phase": "Stopped"}, [{"epoch": 3}]))


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def open_window(self, job):
        window = Dashboard(job)
        window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        window.show()
        self.addCleanup(window.close)
        return window

    def wait_until(self, condition):
        end = time.monotonic() + 5
        while not condition():
            self.assertLess(time.monotonic(), end)
            self.app.processEvents()
            time.sleep(0.01)

    def test_close_requests_stop_and_waits(self):
        def job(report, stop, logs):
            report(model="Example", run="test", phase="Training",
                   total=3, epoch=1, batch=1, batches=4, train_batches=4, val_batches=2)
            if not stop.wait(3):
                raise TimeoutError("Expected a stop request")
            return "Stopped"

        window = self.open_window(job)
        self.wait_until(lambda: window.state.get("batch") == 1)
        self.assertFalse(window.close())
        self.assertTrue(window.worker.stop.is_set())
        self.wait_until(lambda: not window.isVisible())
        self.assertEqual(window.state["phase"], "Stopped")

    def test_history_and_log_filter(self):
        def job(report, stop, logs):
            record = dict(epoch=1, train_time=1, validation_time=0.25,
                          train_loss=2, val_loss=3, mean_iou=0.2,
                          pixel_accuracy=0.5, learning_rate=0.001)
            report(history=[record], labels=["grass"], weights=[1.5],
                   device="cpu", ious=[0.2], epoch=1, total=1, best=0.2)
            for level in (10, 20, 30, 40, 50):
                logs.handle(logging.LogRecord("test", level, "", 0, "entry", (), None))
            return "Completed"

        window = self.open_window(job)
        self.wait_until(lambda: not window.active)
        self.assertTrue(window.isVisible())
        self.assertEqual(window.classes.cellWidget(0, 3).format(), "20.00%")
        self.assertEqual(window.charts.curves["duration"].getData()[1][0], 1.25)
        self.assertNotIn("DEBUG", window.logs.view.toPlainText())
        window.logs.level.setCurrentIndex(0)
        self.assertIn("DEBUG", window.logs.view.toPlainText())
        window.logs.level.setCurrentIndex(4)
        self.assertNotIn("ERROR", window.logs.view.toPlainText())
        self.assertIn("CRITICAL", window.logs.view.toPlainText())
        window.logs.clear()
        self.assertFalse(window.logs.lines)

    def test_failure_is_visible(self):
        def job(report, stop, logs):
            raise RuntimeError("Test exception")

        window = self.open_window(job)
        self.wait_until(lambda: not window.active)
        self.assertEqual(window.state["phase"], "Failed")
        self.assertIn("Test exception", window.logs.view.toPlainText())
        self.assertTrue(window.isVisible())
