"""Thread boundary: one merged progress snapshot and a capped log buffer."""
import logging
import threading
import traceback
from collections import deque


class LiveLog(logging.Handler):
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
