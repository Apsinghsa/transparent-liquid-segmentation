"""Capture the selected system camera and hand off the latest frame for analysis."""

from threading import Condition, Event, Thread
import time

import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer, Slot
from PySide6.QtGui import QImage
from PySide6.QtMultimedia import QCamera, QMediaCaptureSession, QVideoFrame, QVideoSink

from .capture import Frame


def bgr_array(image: QImage) -> np.ndarray:
    image = image.convertToFormat(QImage.Format.Format_BGR888)
    rows = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(image.height(), image.bytesPerLine())
    return rows[:, :image.width() * 3].reshape(image.height(), image.width(), 3).copy()


class CameraCapture(QObject):
    def __init__(self, device, parent=None):
        super().__init__(parent)
        self.device_id = bytes(device.id())
        self.name = device.description()
        self.ready = Event()
        self.done = Event()
        self.error = None
        self.condition = Condition()
        self.stopping = False
        self.next_id = 0
        self.raw = None
        self._latest = None
        self.worker = Thread(target=self._convert_frames, name="camera-conversion", daemon=True)

        self.camera = QCamera(device, self)
        self.media = QMediaCaptureSession(self)
        self.sink = QVideoSink(self)
        self.sink.videoFrameChanged.connect(self._receive, Qt.ConnectionType.DirectConnection)
        self.media.setCamera(self.camera)
        self.media.setVideoSink(self.sink)
        self.camera.errorOccurred.connect(self._camera_error)
        self.startup = QTimer(self)
        self.startup.setSingleShot(True)
        self.startup.setInterval(6000)
        self.startup.timeout.connect(self._check_first_frame)

    def start(self):
        self.worker.start()
        self.startup.start()
        self.camera.start()

    def stop(self):
        with self.condition:
            if self.stopping:
                return
            self.stopping = True
            self.raw = None
            self.condition.notify()
        self.startup.stop()
        self.camera.stop()
        self.media.setCamera(None)

    def latest(self):
        with self.condition:
            return self._latest

    @Slot(QVideoFrame)
    def _receive(self, frame):
        if not frame.isValid():
            return
        with self.condition:
            if self.stopping:
                return
            self.raw = (self.next_id, time.monotonic_ns(), QVideoFrame(frame))
            self.next_id += 1
            self.condition.notify()

    def _convert_frames(self):
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.raw is not None or self.stopping)
                    if self.stopping:
                        return
                    frame_id, capture_ns, raw = self.raw
                    self.raw = None
                image = raw.toImage()
                del raw
                if not image.isNull():
                    converted = Frame(frame_id, capture_ns, bgr_array(image))
                    with self.condition:
                        self._latest = converted
        except (RuntimeError, ValueError) as exc:
            self.error = f"Could not read a frame from {self.name}: {exc}"
        finally:
            self.done.set()

    def _camera_error(self, error, description):
        if error != QCamera.Error.NoError and not self.stopping:
            self.error = f"{self.name}: {description or 'Camera error'}"
            self.stop()

    def _check_first_frame(self):
        if self.latest() is None:
            self.error = f"No frames received from {self.name}"
            self.stop()
