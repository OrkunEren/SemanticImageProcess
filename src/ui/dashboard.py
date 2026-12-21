"""Qt is loaded only by the interactive training entry point."""
import math
import threading
import time

from PySide6 import QtCore as C, QtWidgets as W

from .panels import Charts, Classes, LogPanel, TEAL, AMBER, BLUE
from .training_worker import TrainingWorker, monitor


STYLE = """
QWidget {background:#0a121e; color:#d6e3f3; font: 10pt "Segoe UI";}
QFrame#box, QTableWidget {background:#111d2b; border:1px solid #253447; border-radius:8px;}
QLabel, QCheckBox {background:transparent;}
QLabel#title {font-size:19px; font-weight:650; color:#f4f8ff;}
QLabel#caption {color:#94aac2; font-size:12px;}
QLabel#value {font-size:18px; font-weight:600; color:#f4f8ff;}
QPushButton,QComboBox {background:#22334a; padding:4px 12px; border-radius:5px; border:1px solid #32465d;}
QPushButton:hover,QComboBox:hover {background:#304867;}
QPushButton#stop {color:#ffa79d; background:#34232e; border:1px solid #79434b; padding:7px 15px;}
QPushButton#stop:disabled {color:#aa939b; border-color:#443344;}
QProgressBar {border:none; background:#26384c; border-radius:4px; text-align:center;}
QProgressBar::chunk {background:#45d3b7; border-radius:4px;}
QProgressBar#epoch::chunk {background:#779ff9;}
QProgressBar#iou {background:#192a3c; margin:4px 7px; font:9pt "Consolas";}
QProgressBar#iou::chunk {background:#166a67;}
QTableWidget {alternate-background-color:#152334; font-size:12px;}
QHeaderView::section {background:#1c2c40; color:#adbed3; border:none; padding:6px 2px;}
QPlainTextEdit {background:#0c1521; border:none; padding:3px;}
QSplitter::handle {background:#1d2c41; margin:3px;}
QScrollBar:vertical {background:#0d1724; width:11px;}
QScrollBar::handle:vertical {background:#364962; min-height:22px; border-radius:4px;}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0;}
"""


def clock(seconds):
    minutes, sec = divmod(max(0, int(seconds)), 60)
    return f"{minutes // 60:02}:{minutes % 60:02}:{sec:02}"


def label(text, style="caption"):
    item = W.QLabel(text)
    item.setObjectName(style)
    return item


def card():
    frame = W.QFrame()
    frame.setObjectName("box")
    layout = W.QVBoxLayout(frame)
    layout.setContentsMargins(11, 7, 11, 8)
    layout.setSpacing(3)
    return frame, layout


class Dashboard(W.QMainWindow):
    def __init__(self, train):
        super().__init__()
        self.worker = TrainingWorker(train)
        self.active = True
        self.closing = False
        self.state = {}
        self.started = time.monotonic()
        self.setWindowTitle("SemanticImageProcess  /  Training")
        self.setStyleSheet(STYLE)
        available = self.screen().availableGeometry()
        self.resize(min(1440, available.width() - 40), min(940, available.height() - 80))
        area = W.QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(W.QFrame.Shape.NoFrame)
        self.setCentralWidget(area)
        page = W.QWidget()
        area.setWidget(page)
        root = W.QVBoxLayout(page)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(9)

        header = W.QHBoxLayout()
        root.addLayout(header)
        self.title = label("Segmentation", "title")
        self.phase = label("Preprocessing")
        self.phase.setMinimumWidth(125)
        self.run = label("")
        self.stop = W.QPushButton("Stop training")
        self.stop.setObjectName("stop")
        self.stop.clicked.connect(self.request_stop)
        header.addWidget(self.title)
        header.addSpacing(10)
        header.addWidget(self.phase)
        header.addSpacing(8)
        header.addWidget(self.run)
        header.addStretch()
        self.timing = label("Elapsed  00:00:00      ETA  —")
        header.addWidget(self.timing)
        header.addSpacing(14)
        header.addWidget(self.stop)

        row = W.QHBoxLayout()
        root.addLayout(row)
        self.bars = []
        for key in ("overall", "epoch"):
            frame, column = card()
            text = label("Overall" if key == "overall" else "Epoch progress")
            bar = W.QProgressBar()
            bar.setObjectName(key)
            bar.setFixedHeight(7)
            bar.setTextVisible(False)
            bar.setRange(0, 1000)
            column.addWidget(text)
            column.addWidget(bar)
            row.addWidget(frame, 1)
            self.bars.append((text, bar))

        self.values = {}
        metrics = W.QGridLayout()
        root.addLayout(metrics)
        for i, (key, title) in enumerate([
            ("train_loss", "Train loss"), ("val_loss", "Validation loss"),
            ("pixel_accuracy", "Pixel accuracy"), ("mean_iou", "Mean IoU"),
            ("best", "Best mIoU"), ("best_epoch", "Best epoch"),
            ("lr", "Learning rate"), ("live_speed", "Live · img/s"),
            ("speed", "Epoch avg · img/s"), ("batch", "Batch"),
            ("train_time", "Train time"), ("validation_time", "Validation time")
        ]):
            frame, column = card()
            column.addWidget(label(title))
            self.values[key] = label("—", "value")
            column.addWidget(self.values[key])
            metrics.addWidget(frame, i // 6, i % 6)

        split = W.QSplitter()
        split.setChildrenCollapsible(False)
        split.setHandleWidth(10)
        root.addWidget(split, 1)
        left = W.QSplitter(C.Qt.Orientation.Vertical)
        left.setChildrenCollapsible(False)
        left.setHandleWidth(10)
        self.charts = Charts()
        self.logs = LogPanel()
        left.addWidget(self.charts)
        left.addWidget(self.logs)
        left.setSizes([480, 185])
        split.addWidget(left)
        right = W.QWidget()
        side = W.QVBoxLayout(right)
        side.setContentsMargins(0, 0, 0, 0)
        gpu, column = card()
        self.device = W.QLabel("Compute device")
        self.sensor = label("Waiting for device")
        self.memory = label("")
        for item in (self.device, self.sensor, self.memory):
            column.addWidget(item)
        side.addWidget(gpu)
        self.class_header = label("CLASS PERFORMANCE")
        side.addWidget(self.class_header)
        self.classes = Classes()
        side.addWidget(self.classes, 1)
        split.addWidget(right)
        split.setSizes([1010, 390])
        split.setStretchFactor(0, 1)

        self.timer = C.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(125)
        self.worker.start()
        threading.Thread(target=monitor, args=(self.worker,), daemon=True).start()

    def request_stop(self):
        self.worker.stop.set()
        self.stop.setEnabled(False)
        self.stop.setText("Stopping at boundary…")

    def closeEvent(self, event):
        if self.active:
            self.closing = True
            self.request_stop()
            event.ignore()
        else:
            event.accept()

    def tick(self):
        finished = self.worker.done.is_set()
        changes, records = self.worker.drain(len(self.charts.records))
        lines = self.worker.logs.drain()
        if "error" in changes:
            lines.append((40, changes["error"]))
            self.logs.level.setCurrentIndex(1)
            self.logs.follow.setChecked(True)
        if lines:
            self.logs.lines.extend(lines)
            self.logs.draw(lines)
        if records:
            self.charts.append(records)
            self.state.update(records[-1])
            if "epoch" not in changes:
                self.state["epoch"] = records[-1]["epoch"]
            self.class_header.setText(f"CLASS PERFORMANCE    /    EPOCH {records[-1]['epoch']}")
        s = self.state
        s.update(changes)
        if "model" in changes:
            self.title.setText(s["model"])
            self.run.setText(s["run"])
        if "phase" in changes:
            phase = s["phase"]
            color = {"Failed": "#ff8390", "Stopped": AMBER, "Training": TEAL,
                     "Completed": TEAL, "Checkpointing": AMBER}.get(phase, BLUE)
            self.phase.setText("●  " + phase)
            self.phase.setStyleSheet(f"color:{color};font-weight:600")
        if "labels" in changes:
            self.classes.setup(s["labels"], s["weights"])
            if s.get("device") == "cpu":
                self.device.setText("CPU")
                self.sensor.setText("CUDA unavailable")
        if changes.get("ious") is not None:
            self.classes.scores(s["ious"])
        if "gpu" in changes:
            name, util, temp, allocated, reserved, total = changes["gpu"]
            self.device.setText(name)
            self.sensor.setText(f"GPU load  {util}     •     {temp}     •     {total:.1f} GiB")
            self.memory.setText(f"Allocated  {allocated:.2f} GiB     Reserved  {reserved:.2f} GiB")
        for key, widget in self.values.items():
            if key not in changes and not records:
                continue
            v = s.get(key)
            if v is None or not math.isfinite(v):
                text = "—"
            elif key in ("mean_iou", "best", "pixel_accuracy"):
                text = f"{v:.2%}"
            elif key.endswith("_time"):
                text = f"{v:.2f} s"
            elif key == "lr":
                text = f"{v:.4g}"
            elif key == "batch":
                text = f"{v} / {s.get('batches', 0)}"
            elif key in ("speed", "live_speed"):
                text = f"{v:.1f}"
            elif key == "best_epoch":
                text = str(v)
            else:
                text = f"{v:.4f}"
            widget.setText(text)

        total = s.get("total", 0)
        epoch = s.get("epoch", 0)
        batch = s.get("batch", 0)
        count = s.get("batches", 0)
        train = s.get("train_batches", 0)
        steps = train + s.get("val_batches", 0)
        fraction = (batch + (train if count == s.get("val_batches") and
                    s.get("phase") != "Training" else 0)) / max(steps, 1)
        if epoch and len(self.charts.records) >= epoch:
            fraction = 1
        completed = max(0, epoch - 1 + fraction)
        progress = completed / max(total, 1)
        elapsed = time.monotonic() - self.started
        start = s.get("start", 0)
        eta = "—"
        if not finished and completed > start:
            eta = clock(elapsed * (total - completed) / (completed - start))
        self.timing.setText(f"Elapsed  {clock(elapsed)}      ETA  {eta}")
        self.bars[0][0].setText(f"Overall    {progress:.1%}      /      Epoch  {epoch} of {total}")
        self.bars[1][0].setText(f"Epoch    {fraction:.1%}      /      Batch  {batch} of {count}")
        self.bars[0][1].setValue(round(1000 * progress))
        self.bars[1][1].setValue(round(1000 * fraction))
        if finished:
            self.active = False
            self.timer.stop()
            self.stop.setEnabled(False)
            self.stop.setText("Close")
            self.stop.clicked.disconnect(self.request_stop)
            self.stop.clicked.connect(self.close)
            self.stop.setEnabled(True)
            if self.closing and s["phase"] != "Failed":
                self.close()


def launch(train):
    app = W.QApplication([])
    window = Dashboard(train)
    window.show()
    app.exec()
    return int(window.state.get("phase") == "Failed")
