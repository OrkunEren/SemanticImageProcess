"""Desktop dashboard and its thread boundary. Only the interactive launch imports Qt."""

from collections import deque
import logging
import math
import threading
import time
import traceback

from PySide6 import QtCore as C, QtGui as G, QtWidgets as W
import pyqtgraph as pg


TEAL = "#4ddbc1"
BLUE = "#85afff"
AMBER = "#ffc37a"
COLORS = {10: "#93a5bc", 20: "#86c7ff", 30: AMBER, 40: "#ff8390", 50: "#ef92ff"}

B_CARDS = [
    ("mean_iou", "mIoU · 3 karar"), ("false_safe_rate", "False Safe Rate ↓"),
    ("landing_recall", "Landing Recall ↑"), ("best", "En iyi mIoU"),
    ("best_epoch", "En iyi epoch"), ("lr", "Learning rate"),
    ("train_loss", "Train loss"), ("val_loss", "Validation loss"),
    ("live_speed", "Anlık · yama/sn"), ("batch", "Batch"),
    ("train_time", "Eğitim süresi"), ("validation_time", "Doğrulama süresi"),
]
B_SCORES = [("mean_iou", "mIoU", TEAL), ("false_safe_rate", "FSR", AMBER),
            ("landing_recall", "Recall", BLUE)]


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


class LiveLog(logging.Handler):
    """Queue bounded, formatted messages for the Qt thread."""

    def __init__(self):
        super().__init__()
        self.lines = deque(maxlen=1000)
        self.setFormatter(logging.Formatter(
            "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s", "%H:%M:%S"))

    def emit(self, record):
        self.lines.append((record.levelno, self.format(record)[:12000]))

    def drain(self):
        with self.lock:
            lines = list(self.lines)
            self.lines.clear()
        return lines


class TrainingWorker(threading.Thread):
    """Coalesce progress under a lock, retaining every completed epoch for the plots."""

    def __init__(self, train):
        super().__init__(name="training")
        self.train = train
        self.stop = threading.Event()
        self.done = threading.Event()
        self.logs = LiveLog()
        self.lock = threading.Lock()
        self.pending = {}
        self.history = []

    def publish(self, **fields):
        with self.lock:
            if "history" in fields:
                self.history = fields.pop("history")
            if "record" in fields:
                self.history.append(fields.pop("record"))
            self.pending.update(fields)

    def drain(self, offset):
        with self.lock:
            changes, self.pending = self.pending, {}
            return changes, self.history[offset:]

    def run(self):
        try:
            phase = self.train(self.publish, self.stop, self.logs)
            self.publish(phase=phase)
        except BaseException:
            self.publish(phase="Failed", error=traceback.format_exc())
        finally:
            self.done.set()


def monitor(worker):
    """Only query the allocator after the training thread initialized CUDA."""
    import torch

    nv = handle = None
    try:
        while not worker.done.wait(2):
            if not torch.cuda.is_initialized():
                continue
            try:
                props = torch.cuda.get_device_properties(0)
                if nv is None:
                    nv = False
                    try:
                        import pynvml
                        pynvml.nvmlInit()
                        nv = pynvml
                        handle = nv.nvmlDeviceGetHandleByUUID(str(props.uuid))
                    except Exception:
                        pass
                util = temp = "—"
                if handle is not None:
                    try:
                        util = f"{nv.nvmlDeviceGetUtilizationRates(handle).gpu}%"
                    except Exception:
                        pass
                    try:
                        temp = f"{nv.nvmlDeviceGetTemperature(handle, 0)} °C"
                    except Exception:
                        pass
                gib = 1024 ** 3
                worker.publish(gpu=(props.name, util, temp,
                                    torch.cuda.memory_allocated(0) / gib,
                                    torch.cuda.memory_reserved(0) / gib,
                                    props.total_memory / gib))
            except Exception:
                return  # Telemetry is optional.
    finally:
        if nv:
            try:
                nv.nvmlShutdown()
            except Exception:
                pass


class Charts(W.QWidget):
    def __init__(self, scores=None):
        super().__init__()
        grid = W.QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        self.axes = []
        self.curves = {}
        self.records = []
        for i, (title, series) in enumerate([
            ("Loss", [("train_loss", "Train", TEAL), ("val_loss", "Validation", AMBER)]),
            ("Scores · %", scores or [("mean_iou", "mIoU", TEAL), ("pixel_accuracy", "Accuracy", BLUE)]),
            ("Learning rate", [("learning_rate", "", BLUE)]),
            ("Epoch time · s", [("duration", "", AMBER)])
        ]):
            plot = pg.PlotWidget(background="#111d2b")
            if len(series) > 1:
                title += "   " + "   ".join(
                    f'<span style="color:{color}">● {name}</span>'
                    for _, name, color in series
                )
            plot.setTitle(title, color="#e3eaf5", size="10pt")
            plot.showGrid(x=True, y=True, alpha=0.13)
            plot.setMouseEnabled(x=False, y=False)
            plot.hideButtons()
            plot.setMenuEnabled(False)
            plot.getAxis("bottom").setLabel("Epoch")
            plot.getAxis("bottom").setTickSpacing(1, 1)
            plot.getAxis("left").enableAutoSIPrefix(False)
            plot.setMinimumSize(225, 140)
            if i == 2:
                self.rate_plot = plot
            for key, label, color in series:
                self.curves[key] = plot.plot(name=label or None, pen=pg.mkPen(color, width=2),
                                             symbol="o", symbolSize=5, symbolBrush=color,
                                             symbolPen=None)
            grid.addWidget(plot, i // 2, i % 2)
            self.axes.append(plot.getAxis("bottom"))

    def append(self, records):
        self.records.extend(records)
        x = [r["epoch"] for r in self.records]
        for key, curve in self.curves.items():
            if key == "duration":
                y = [r["train_time"] + r["validation_time"] for r in self.records]
            else:
                scale = 100 if key in ("mean_iou", "pixel_accuracy", "false_safe_rate", "landing_recall") else 1
                y = [r.get(key, math.nan) * scale for r in self.records]
            curve.setData(x, y)
            if key == "learning_rate" and any(math.isfinite(v) for v in y):
                peak = max(v for v in y if math.isfinite(v))
                self.rate_plot.setYRange(0, max(peak * 1.2, 1e-12), padding=0)
        step = max(1, math.ceil(x[-1] / 7))
        for axis in self.axes:
            axis.setTickSpacing(step, step)


class LogPanel(W.QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("box")
        self.lines = deque(maxlen=1000)
        layout = W.QVBoxLayout(self)
        row = W.QHBoxLayout()
        layout.addLayout(row)
        row.addWidget(W.QLabel("EVENT LOG"))
        row.addStretch()
        self.level = W.QComboBox()
        for level in COLORS:
            self.level.addItem(logging.getLevelName(level) + " +", level)
        self.level.setCurrentIndex(1)
        self.follow = W.QCheckBox("Auto-scroll")
        self.follow.setChecked(True)
        clear = W.QPushButton("Clear")
        for widget in (self.level, self.follow, clear):
            row.addWidget(widget)
        self.view = W.QPlainTextEdit()
        self.view.setReadOnly(True)
        self.view.setMaximumBlockCount(1000)
        self.view.setFont(G.QFont("Consolas", 9))
        layout.addWidget(self.view)
        clear.clicked.connect(self.clear)
        self.level.currentIndexChanged.connect(self.refresh)

    def clear(self):
        self.lines.clear()
        self.view.clear()

    def refresh(self):
        self.view.clear()
        self.draw(self.lines)

    def draw(self, lines):
        bar = self.view.verticalScrollBar()
        old = bar.value()
        cursor = G.QTextCursor(self.view.document())
        cursor.movePosition(G.QTextCursor.MoveOperation.End)
        cursor.beginEditBlock()
        for level, text in lines:
            if level >= self.level.currentData():
                fmt = G.QTextCharFormat()
                fmt.setForeground(G.QColor(COLORS.get(level, "#ffffff")))
                cursor.insertText(text + "\n", fmt)
        cursor.endEditBlock()
        bar.setValue(bar.maximum() if self.follow.isChecked() else old)


class Classes(W.QTableWidget):
    def __init__(self):
        super().__init__(0, 4)
        self.setHorizontalHeaderLabels(["ID", "Class", "Weight", "IoU"])
        self.verticalHeader().hide()
        self.verticalHeader().setDefaultSectionSize(26)
        self.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionMode(W.QAbstractItemView.SelectionMode.NoSelection)
        self.setShowGrid(False)
        self.setAlternatingRowColors(True)
        self.setColumnWidth(0, 34)
        self.setColumnWidth(1, 100)
        self.setColumnWidth(2, 64)
        self.horizontalHeader().setStretchLastSection(True)
        self.setMinimumWidth(315)

    def setup(self, labels, weights):
        self.setRowCount(len(labels))
        for i, (name, weight) in enumerate(zip(labels, weights)):
            for column, value in enumerate([str(i), name, f"{weight:.3f}"]):
                self.setItem(i, column, W.QTableWidgetItem(value))
            bar = W.QProgressBar()
            bar.setRange(0, 10000)
            bar.setValue(0)
            bar.setFormat("—")
            bar.setObjectName("iou")
            self.setCellWidget(i, 3, bar)

    def scores(self, values):
        for i, value in enumerate(values):
            bar = self.cellWidget(i, 3)
            valid = math.isfinite(value)
            bar.setValue(round(value * 10000) if valid else 0)
            bar.setFormat(f"{value:.2%}" if valid else "—")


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
    def __init__(self, train, b_info=None, *, auto_start=True, cards=None, scores=None):
        super().__init__()
        self.b_info = b_info
        if b_info is not None:
            cards, scores = B_CARDS, B_SCORES
        self.worker = TrainingWorker(train)
        self.active = False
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
        if b_info is None:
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
        for i, (key, title) in enumerate(cards or [
            ("train_loss", "Train loss"), ("val_loss", "Validation loss"),
            ("pixel_accuracy", "Pixel accuracy"), ("mean_iou", "Mean IoU"),
            ("best", "Best mIoU"), ("best_epoch", "Best epoch"),
            ("lr", "Learning rate"), ("live_speed", "Live · samples/s"),
            ("speed", "Epoch avg · samples/s"), ("batch", "Batch"),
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
        self.charts = Charts(scores)
        self.logs = LogPanel()
        left.addWidget(self.charts)
        left.addWidget(self.logs)
        left.setSizes([480, 185])
        split.addWidget(left)
        right = W.QWidget()
        side = W.QVBoxLayout(right)
        self.side = side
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
        if b_info is not None:
            self._prepare_b(b_info)
        if auto_start and (b_info is None or b_info.get("resume_run")):
            self.start_training()

    def _prepare_b(self, info):
        """Render the current project settings without starting either worker."""
        height, width = info["patch_size"]
        self.setWindowTitle("SemanticImageProcess  /  B · Çatı · Metrikler")
        self.title.setText(f"B   /   U-Net 32   ·   Batch {info['batch_size']}   ·   BF16")
        self.phase.setText("●  Hazır")
        self.phase.setStyleSheet(f"color:{TEAL};font-weight:600")
        self.run.setText(f"{len(info['names'])} sınıf   ·   D09 çatı → inilebilir")
        if info.get("mix"):
            self.setWindowTitle("SemanticImageProcess  /  B · SegFly · Metrikler")
            self.run.setText("B · 10 sınıf   /   %60 mevcut · %30 SegFly · %10 düzeltilmiş")
        self.timing.setText("Başlat bekleniyor")
        if info.get("init_epoch") is not None:
            self.timing.setText(f"B{info['init_epoch']} ağırlıkları · Başlat bekleniyor")
        self.state.update(total=info["epochs"], lr=info["learning_rate"], batch=0,
                          train_batches=info["train_batches"], val_batches=info["val_batches"],
                          batches=info["train_batches"])
        self.values["lr"].setText(f"{info['learning_rate']:.4g}")
        self.values["batch"].setText(f"0 / {info['train_batches']}")
        self.bars[0][0].setText(
            f"Epoch  0 / {info['epochs']}    ·    {info['train_frames']} eğitim ve "
            f"{info['val_frames']} doğrulama görüntüsü")
        self.bars[1][0].setText(
            f"Eğitim  {info['train_samples']} yama / {info['train_batches']} batch    ·    "
            f"Doğrulama  {info['val_samples']} yama / {info['val_batches']} batch")
        for _, bar in self.bars:
            bar.setValue(0)
        self.stop.setText("Başlat")
        self.stop.setMinimumWidth(125)
        self.stop.setStyleSheet("QPushButton {background:#4ddbc1;color:#07242b;font-weight:bold;"
                                "border:0;padding:9px 18px;} QPushButton:hover {background:#85efd9;}")
        self.stop.setAutoDefault(False)
        self.stop.setFocusPolicy(C.Qt.FocusPolicy.ClickFocus)
        self.stop.clicked.connect(self.start_training)
        self.device.setText(f"CUDA  ·  BF16    /    {height} × {width} yama")
        self.sensor.setText("GPU ölçümleri eğitimle başlayacak.")
        self.memory.setText("Sınıf ağırlıkları eğitim verisinden hesaplandı.")
        self.class_header.setText("SINIFLAR   /   DOĞRULAMA IoU")
        self.classes.setColumnWidth(1, 175)
        self.classes.setColumnWidth(2, 55)
        self.classes.setMinimumWidth(375)
        self.classes.setup(info["names"], info["weights"])
        for i, name in enumerate(info["names"]):
            self.classes.item(i, 1).setToolTip(name)

        self.side.addWidget(label("KARIŞIKLIK MATRİSİ   /   Gerçek ↓    Tahmin →"))
        self.cm = W.QTableWidget(3, 3)
        names = ["İnilebilir", "İnilemez", "Koşullu"]
        self.cm.setHorizontalHeaderLabels(names)
        self.cm.setVerticalHeaderLabels(names)
        self.cm.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.Stretch)
        self.cm.verticalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.Stretch)
        self.cm.setFixedHeight(128)
        self.cm.setSelectionMode(W.QAbstractItemView.SelectionMode.NoSelection)
        self.cm.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
        for r in range(3):
            for c in range(3):
                item = W.QTableWidgetItem("—")
                item.setTextAlignment(C.Qt.AlignmentFlag.AlignCenter)
                item.setForeground(G.QColor(TEAL if c == r else AMBER if (r, c) == (1, 0) else BLUE))
                self.cm.setItem(r, c, item)
        self.side.addWidget(self.cm)
        messages = [
            "B hazır. Eğitimi başlatmak için sağ üstteki Başlat düğmesine basın.",
            f"Özgün boyutta {height} × {width} yamalar   ·   D09 → 0   ·   M02 ve U01 → 4   ·   255 eğitim dışı",
            "Her epoch sonunda kayıt alınır. Durdur düğmesi mevcut epoch sonunda eğitimi sonlandırır.",
        ]
        if info.get("mix"):
            messages[1] = (f"Özgün boyutta {height} × {width} yamalar   ·   D09 → 0   ·   "
                           "D08 ve S07 → 9   ·   M12 → 5   ·   255 eğitim dışı")
        if info.get("resume_run"):
            messages[0] = f"{info['resume_run']} · Eğitim son kaydedilen epoch'tan devam edecek."
        elif info.get("init_epoch") is not None:
            messages.insert(1, f"Başlangıç ağırlıkları B{info['init_epoch']} modelinden alınacak. "
                               "Yeni eğitim 1. epoch ile başlar. Adam ve zamanlayıcı sıfırlanır.")
        self.logs.lines.extend((logging.INFO, message) for message in messages)
        self.logs.refresh()

    def _update_confusion(self, matrix):
        for i, row in enumerate(matrix):
            total = sum(row)
            for j, n in enumerate(row):
                cell = self.cm.item(i, j)
                cell.setText(f"{n/total:.2%}" if total else "—")
                cell.setToolTip(f"{n:,} / {total:,} piksel")

    def start_training(self):
        if self.worker.ident is not None or self.active:
            return
        if self.b_info is not None:
            self.stop.clicked.disconnect(self.start_training)
            self.stop.setStyleSheet("")
            self.stop.setText("Durdur")
            self.stop.clicked.connect(self.request_stop)
            self.phase.setText("●  Hazırlanıyor")
            self.timing.setText("Kayıt yükleniyor…" if self.b_info.get("resume_run") else "Eğitim hazırlanıyor…")
            self.run.clear()
        self.active = True
        self.started = time.monotonic()
        self.timer.start(125)
        self.worker.start()
        threading.Thread(target=monitor, args=(self.worker,), daemon=True).start()

    def request_stop(self):
        self.worker.stop.set()
        self.stop.setEnabled(False)
        self.stop.setText("Epoch sonunda duracak…" if self.b_info is not None else "Stopping at boundary…")

    def closeEvent(self, event):
        if self.active:
            self.closing = True
            self.request_stop()
            event.ignore()
        else:
            event.accept()

    def tick(self):
        """Consume a progress snapshot on the Qt thread and refresh the visible controls."""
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
            heading = "SINIFLAR · DOĞRULAMA IoU" if self.b_info is not None else "CLASS PERFORMANCE"
            self.class_header.setText(f"{heading}    /    EPOCH {records[-1]['epoch']}")
        s = self.state
        s.update(changes)
        if "model" in changes:
            self.title.setText(s["model"])
        if "run" in changes:
            self.run.setText(s["run"])
        if self.b_info is not None and ("confusion" in changes or records) and s.get("confusion") is not None:
            self._update_confusion(s["confusion"])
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
            elif key in ("mean_iou", "best", "pixel_accuracy", "false_safe_rate", "landing_recall"):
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
        if self.b_info is not None and s.get("phase", "").startswith(("B44 · ", "Yeni B · ")):
            self.bars[1][0].setText(f"{s['phase']}     {batch} / {count}")
            self.bars[1][1].setValue(round(1000 * batch / max(1, count)))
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


def launch(train, b_info=None):
    app = W.QApplication([])
    window = Dashboard(train, b_info=b_info)
    window.show()
    if b_info is not None:
        window.raise_()
        window.activateWindow()
    app.exec()
    return int(window.state.get("phase") == "Failed")
