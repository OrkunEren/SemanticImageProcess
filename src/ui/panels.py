from collections import deque
import logging
import math

from PySide6 import QtCore as C, QtGui as G, QtWidgets as W
import pyqtgraph as pg

TEAL = "#4ddbc1"
BLUE = "#85afff"
AMBER = "#ffc37a"
COLORS = {10: "#93a5bc", 20: "#86c7ff", 30: AMBER, 40: "#ff8390", 50: "#ef92ff"}


class Charts(W.QWidget):
    def __init__(self):
        super().__init__()
        grid = W.QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        self.axes = []
        self.curves = {}
        self.records = []
        for i, (title, series) in enumerate([
            ("Loss", [("train_loss", "Train", TEAL), ("val_loss", "Validation", AMBER)]),
            ("Scores · %", [("mean_iou", "mIoU", TEAL), ("pixel_accuracy", "Accuracy", BLUE)]),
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
                scale = 100 if key in ("mean_iou", "pixel_accuracy") else 1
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

