"""Qt WebSocket session shared by the replay command and desktop UI."""

from concurrent.futures import ThreadPoolExecutor
import json
import time

from PySide6.QtCore import QByteArray, QObject, QTimer, QUrl, Signal
from PySide6.QtWebSockets import QWebSocket
import cv2

from .protocol import encode_frame


CONNECT_TIMEOUT = 10.0
FRAME_TIMEOUT = 10.0
RECONNECT_DELAY = 1.0
RESULT_TTL = 1.0


class Session(QObject):
    preview = Signal(object)
    result = Signal(object, object)
    status = Signal(str, str)
    finished = Signal(str)

    def __init__(self, capture, url, diagnostics=False, parent=None):
        super().__init__(parent)
        self.capture = capture
        self.url = QUrl(url)
        if self.url.scheme() not in ("ws", "wss") or not self.url.host():
            raise ValueError("Enter a ws:// or wss:// server URL")
        self.diagnostics = diagnostics
        self.encoder = ThreadPoolExecutor(max_workers=1, thread_name_prefix="jpeg")
        self.encoding = None
        self.pending = None
        self.socket = None
        self.generation = 0
        self.last_preview_id = -1
        self.preview_shape = None
        self.last_sent = -1
        self.reconnect_at = 0.0
        self.deadline = 0.0
        self.result_expires_at = None
        self.control = None
        self.running = False
        self.timer = QTimer(self)
        self.timer.setInterval(10)
        self.timer.timeout.connect(self._tick)

    def start(self):
        self.running = True
        self.capture.start()
        self.timer.start()
        self._connect()

    def stop(self):
        if not self.running:
            return
        self.running = False
        self.timer.stop()
        self.capture.stop()
        self.encoder.shutdown(wait=False, cancel_futures=True)
        socket, self.socket = self.socket, None
        if socket is not None:
            if socket.isValid():
                socket.sendTextMessage(json.dumps({"type": "stop"}))
                socket.close()
            else:
                socket.abort()
            socket.deleteLater()
        self._clear_result()

    def change_url(self, url):
        self.url = QUrl(url)
        if self.socket is not None:
            self._lost(self.socket, "")
        self.reconnect_at = 0.0

    def reset(self):
        if self.control is not None or self.socket is None or not self.socket.isValid():
            return
        self.pending = None
        self.generation += 1
        self.last_sent = self.last_preview_id
        self._clear_result()
        self._send_control("reset")
        self.status.emit("Finding glass", "")

    def _clear_result(self):
        self.result_expires_at = None
        self.result.emit(None, None)

    def _send_control(self, command):
        self.control = command
        self.deadline = time.monotonic() + CONNECT_TIMEOUT
        self.socket.sendTextMessage(json.dumps({"type": command, "diagnostics": self.diagnostics}))

    def _connect(self):
        socket = QWebSocket(parent=self)
        self.socket = socket
        socket.connected.connect(lambda: self._connected(socket))
        socket.disconnected.connect(lambda: self._lost(socket, "Connection closed"))
        socket.errorOccurred.connect(lambda _error: self._lost(socket, socket.errorString()))
        socket.textMessageReceived.connect(lambda message: self._received(socket, message))
        self.deadline = time.monotonic() + CONNECT_TIMEOUT
        self.status.emit("Connecting", "")
        socket.open(self.url)

    def _connected(self, socket):
        if socket is self.socket:
            self._send_control("start")

    def _lost(self, socket, reason):
        if socket is not self.socket:
            return
        self.socket = None
        self.pending = None
        self.generation += 1
        self.last_sent = -1
        self.control = None
        socket.abort()
        socket.deleteLater()
        self.reconnect_at = time.monotonic() + RECONNECT_DELAY
        self._clear_result()
        self.status.emit("Connecting", reason)

    def _received(self, socket, message):
        if socket is not self.socket:
            return
        try:
            payload = json.loads(message)
            kind = payload["type"]
        except (ValueError, KeyError, TypeError):
            self._lost(socket, "Invalid response from the GPU service")
            return
        if kind in ("start", "reset") and kind == self.control:
            self.control = None
            self.deadline = 0.0
            self.status.emit("Finding glass", "")
            self.capture.ready.set()
            return
        if kind == "error":
            self._lost(socket, str(payload.get("reason", "GPU service error")))
            return

        frame = self.pending
        if (kind != "result" or self.control is not None or frame is None
                or payload.get("frame_id") != frame.id or payload.get("capture_ns") != frame.capture_ns):
            return
        self.pending = None
        self.deadline = 0.0
        height, width = frame.image.shape[:2]
        if (payload.get("width", width), payload.get("height", height)) != (width, height):
            self._clear_result()
            self.status.emit("Measurement unavailable", "Result dimensions do not match the frame")
            return
        captured_at = frame.capture_ns / 1e9
        displayed_at = time.monotonic()
        measuring = payload.get("status") == "measuring"
        if measuring and captured_at + RESULT_TTL <= displayed_at:
            self._clear_result()
            self.status.emit("Measurement unavailable", "Result expired before display")
            return
        statuses = {"finding_glass": "Finding glass", "measuring": "Measuring"}
        self.status.emit(statuses.get(payload.get("status"), "Measurement unavailable"),
                         payload.get("reason") or "")
        self.result_expires_at = (captured_at if measuring else displayed_at) + RESULT_TTL
        self.result.emit(frame, payload)

    def _tick(self):
        latest = self.capture.latest()
        if latest is not None and latest.id != self.last_preview_id:
            self.last_preview_id = latest.id
            if self.preview_shape is not None and latest.image.shape != self.preview_shape:
                self._clear_result()
                self.reset()
            self.preview_shape = latest.image.shape
            self.preview.emit(latest)

        now = time.monotonic()
        if self.capture.done.is_set():
            drained = (
                self.pending is None and self.encoding is None and self.control is None
                and (latest is None or self.last_sent >= latest.id)
            )
            if self.capture.error or drained:
                error = self.capture.error or ""
                self.stop()
                self.finished.emit(error)
                return
        if self.result_expires_at is not None and now >= self.result_expires_at:
            self._clear_result()
            self.status.emit("Measurement unavailable", "Waiting for a fresh result")

        if self.socket is None:
            if now >= self.reconnect_at:
                self._connect()
            return
        if self.deadline and now >= self.deadline:
            self._lost(self.socket, "GPU service timed out")
            return
        if self.pending is not None or self.control is not None or not self.socket.isValid():
            return
        if self.encoding is None:
            if latest is not None and latest.id > self.last_sent:
                self.last_sent = latest.id
                self.encoding = (self.generation, latest, self.encoder.submit(
                    encode_frame, latest.id, latest.capture_ns, latest.image,
                ))
            return

        generation, frame, future = self.encoding
        if not future.done():
            return
        self.encoding = None
        if generation != self.generation:
            return
        try:
            data = future.result()
        except (ValueError, cv2.error) as exc:
            self._clear_result()
            self.status.emit("Measurement unavailable", str(exc))
            return
        self.pending = frame
        self.deadline = now + FRAME_TIMEOUT
        self.socket.sendBinaryMessage(QByteArray(data))
