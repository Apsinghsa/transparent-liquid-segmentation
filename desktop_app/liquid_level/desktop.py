"""Desktop controls, live preview, and frame-matched liquid-level overlays."""

import argparse
from collections import Counter, deque
from pathlib import Path
import sys
import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtMultimedia import QMediaDevices
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel,
    QProgressBar, QPushButton, QVBoxLayout, QWidget,
)

from .camera import CameraCapture
from .capture import Capture
from .local_models import CPU_PROVIDER, GPU_PROVIDER, cpu_name
from .local_session import LocalSession, LocalWorker
from .local_verify import verify_reference
from .theme import ACCENT, GLASS, INK, MUTED, WATER, WINDOW_ICON, apply_theme, card, draw_glyph, icon, label
from .windows_adapters import windows_adapters


READING_FRESHNESS_SECONDS = 1.0


class VideoPanel(QWidget):
    def __init__(self, placeholder, glyph):
        super().__init__()
        self.placeholder = placeholder
        self.glyph = glyph
        self.image = QImage()
        self.payload = {}
        self.masks = {}
        self.setMinimumSize(280, 195)

    def show_frame(self, frame, payload=None):
        self.image = QImage()
        self.payload = payload or {}
        self.masks = {}
        if frame is not None:
            image = frame.image
            height, width = image.shape[:2]
            self.image = QImage(image.data, width, height, image.strides[0], QImage.Format.Format_BGR888).copy()
        for name, data in self.payload.get("masks", {}).items():
            mask = np.ascontiguousarray(data, dtype=np.uint8) * 255
            height, width = mask.shape
            alpha = QImage(mask.data, width, height, mask.strides[0], QImage.Format.Format_Alpha8)
            overlay = QImage(width, height, QImage.Format.Format_ARGB32)
            overlay.fill(GLASS if name == "glass" else WATER)
            overlay.setAlphaChannel(alpha)
            self.masks[name] = overlay
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        bounds = QRectF(self.rect())
        corners = QPainterPath()
        corners.addRoundedRect(bounds, 15, 15)
        if self.image.isNull():
            shade = QLinearGradient(bounds.topLeft(), bounds.bottomRight())
            shade.setColorAt(0.0, QColor("#f4f2ef"))
            shade.setColorAt(1.0, QColor("#eae7e3"))
            painter.fillPath(corners, shade)
            center = bounds.center()
            badge = QRectF(center.x() - 24, center.y() - 39, 48, 48)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#fcfbfa"))
            painter.drawRoundedRect(badge, 15, 15)
            draw_glyph(painter, self.glyph, badge.adjusted(12, 12, -12, -12), MUTED)
            painter.setPen(QColor(MUTED))
            painter.drawText(QRectF(8, center.y() + 18, bounds.width() - 16, 28),
                             Qt.AlignmentFlag.AlignCenter, self.placeholder)
            return

        painter.fillPath(corners, QColor("#242321"))
        painter.setClipPath(corners)

        width, height = self.image.width(), self.image.height()
        scale = min(self.width() / width, self.height() / height)
        painter.translate((self.width() - width * scale) / 2, (self.height() - height * scale) / 2)
        painter.scale(scale, scale)
        frame = QRectF(0, 0, width, height)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(frame, self.image)
        crop = self.payload.get("crop")
        outline = self.payload.get("outline")
        row = self.payload.get("waterline_y")

        painter.setOpacity(0.30)
        if "glass" in self.masks:
            painter.drawImage(frame, self.masks["glass"])
        if "liquid" in self.masks and crop:
            left, top, right, bottom = crop
            painter.drawImage(QRectF(left, top, right - left, bottom - top), self.masks["liquid"])
        painter.setOpacity(1.0)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if outline:
            pen = QPen(GLASS, 2)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.drawPolygon(QPolygonF([QPointF(x, y) for x, y in outline]))
        if outline and row is not None:
            pen = QPen(WATER, 3)
            pen.setCosmetic(True)
            xs = [x for x, _ in outline]
            start, end = QPointF(min(xs), row), QPointF(max(xs), row)
            backing = QPen(QColor("#432b22"), 5)
            backing.setCosmetic(True)
            painter.setPen(backing)
            painter.drawLine(start, end)
            painter.setPen(pen)
            painter.drawLine(start, end)


class Window(QWidget):
    def __init__(self, source=None):
        super().__init__()
        self.setWindowTitle("Liquid Level")
        self.setWindowIcon(QIcon(WINDOW_ICON))
        self.setObjectName("dashboard")
        self.resize(1270, 700)
        self.session = None
        self.worker = LocalWorker()
        self.previous_capture = None
        self.recording = source
        self.preview_history = deque()
        self.analyzed_history = deque()
        self.valid_history = deque()
        self.metrics_since = 0.0
        self.reading_capture_ns = None
        self.camera = QComboBox()
        self.camera.setAccessibleName("Camera")
        self.camera.setPlaceholderText("No cameras detected")
        self.camera.setMinimumWidth(200)
        self.camera.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.source = label("" if source is None else source.name, "muted")
        self.source.setWordWrap(True)
        self.open_button = QPushButton("Open recording…")
        self.camera_button = QPushButton("Use camera")
        self.start_button = QPushButton("Start")
        self.start_button.setObjectName("primary")
        self.stop_button = QPushButton("Stop")
        self.reset_button = QPushButton("Reset glass")
        self.diagnostics = QCheckBox("Diagnostic masks")
        self.live = VideoPanel("Start a camera or recording", "camera")
        self.analyzed = VideoPanel("Waiting for an analyzed frame", "analyze")
        self.live_resolution = label("", "muted")

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 22, 24, 24)
        root.setSpacing(16)
        root.addLayout(self._header())
        root.addWidget(self._controls())

        content = QHBoxLayout()
        content.setSpacing(14)
        content.addWidget(self._video_card("Live preview", "camera", self.live), 1)
        content.addWidget(self._video_card("Analyzed frame", "analyze", self.analyzed), 1)

        readings = QVBoxLayout()
        readings.setSpacing(14)
        readings.setContentsMargins(0, 0, 0, 0)
        readings.addWidget(self._fill_card())
        readings.addWidget(self._session_card(), 1)
        sidebar = QWidget()
        sidebar.setLayout(readings)
        sidebar.setFixedWidth(252)
        content.addWidget(sidebar)
        root.addLayout(content, 1)

        self.open_button.clicked.connect(self.open_recording)
        self.camera_button.clicked.connect(self.use_camera)
        self.camera.activated.connect(self.use_camera)
        self.start_button.clicked.connect(self.start)
        self.stop_button.clicked.connect(self.stop)
        self.reset_button.clicked.connect(self.reset)
        self.metrics_timer = QTimer(self)
        self.metrics_timer.setInterval(250)
        self.metrics_timer.timeout.connect(self.update_metrics)
        self.release_timer = QTimer(self)
        self.release_timer.setInterval(100)
        self.release_timer.timeout.connect(self._check_release)
        self.media_devices = QMediaDevices(self)
        self.media_devices.videoInputsChanged.connect(self.refresh_cameras)
        self.refresh_cameras()
        self.setFocus(Qt.FocusReason.OtherFocusReason)

    def _header(self):
        header = QHBoxLayout()
        header.setSpacing(12)
        header.addWidget(icon("drop", 48, ACCENT, INK))
        identity = QVBoxLayout()
        identity.setSpacing(0)
        identity.addWidget(label("Pick & Pour", "brand"))
        identity.addWidget(label("Liquid level", "muted"))
        header.addLayout(identity)
        header.addStretch()

        device, layout = card()
        layout.setContentsMargins(16, 10, 16, 10)
        layout.setSpacing(5)
        layout.addWidget(label("Local inference", "label"))
        self.device_picker = QComboBox()
        self.device_picker.setAccessibleName("Inference device")
        self.device_picker.addItem("Auto", None)
        try:
            adapters = windows_adapters()
        except OSError as exc:
            adapters = []
            self.device_picker.setToolTip(f"Could not list Windows GPUs. {exc}")
        counts = Counter(adapter.name for adapter in adapters)
        for adapter in adapters:
            name = adapter.name
            if counts[name] > 1:
                name = f"{name} (adapter {adapter.index})"
            self.device_picker.addItem(name, adapter)
        self.device_picker.addItem(cpu_name(), CPU_PROVIDER)
        layout.addWidget(self.device_picker)
        self.compute_device = label("", "muted")
        self.compute_device.setTextFormat(Qt.TextFormat.PlainText)
        self.compute_device.hide()
        layout.addWidget(self.compute_device)
        header.addWidget(device)
        return header

    def _controls(self):
        panel, layout = card()
        layout.setContentsMargins(14, 11, 14, 11)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(label("Camera", "label"))
        row.addWidget(self.camera)
        row.addWidget(self.camera_button)
        row.addWidget(self.open_button)
        row.addWidget(self.source, 1)
        row.addWidget(self.diagnostics)
        row.addSpacing(8)
        row.addWidget(self.reset_button)
        row.addWidget(self.stop_button)
        row.addWidget(self.start_button)
        layout.addLayout(row)
        return panel

    def _video_card(self, title, glyph, panel):
        frame, layout = card()
        heading = QHBoxLayout()
        heading.setSpacing(9)
        heading.addWidget(icon(glyph, 32, "#f1efec", INK))
        heading.addWidget(label(title, "heading"))
        heading.addStretch()
        layout.addLayout(heading)
        layout.addWidget(panel, 1)
        footer = QWidget()
        footer.setFixedHeight(20)
        footer_layout = QHBoxLayout(footer)
        footer_layout.setContentsMargins(0, 0, 0, 0)
        footer_layout.setSpacing(8)
        if panel is self.analyzed:
            for name, color in (("Glass outline", "#358463"), ("Waterline", "#d84f32")):
                dot = QLabel()
                dot.setFixedSize(8, 8)
                dot.setStyleSheet(f"background: {color}; border-radius: 4px;")
                footer_layout.addWidget(dot)
                footer_layout.addWidget(label(name, "muted"))
                footer_layout.addSpacing(4)
        else:
            footer_layout.addWidget(self.live_resolution)
        footer_layout.addStretch()
        layout.addWidget(footer)
        return frame

    def _fill_card(self):
        frame, layout = card()
        layout.setSpacing(8)
        heading = QHBoxLayout()
        self.fill_heading = label("Fill level", "heading")
        self.reading_age = label("", "muted")
        heading.addWidget(self.fill_heading)
        heading.addStretch()
        heading.addWidget(self.reading_age)
        layout.addLayout(heading)
        self.fill = label("—%", "fill")
        layout.addWidget(self.fill)

        self.level = QProgressBar()
        self.level.setObjectName("level")
        self.level.setAccessibleName("Fill level")
        self.level.setRange(0, 1000)
        self.level.setValue(0)
        self.level.setTextVisible(False)
        self.level.setFixedHeight(10)
        layout.addWidget(self.level)
        layout.addSpacing(4)

        heights = QHBoxLayout()
        heights.setSpacing(8)
        self.water_height = label("— px", "height")
        self.glass_height = label("— px", "height")
        for title, value in (("Water height", self.water_height), ("Glass height", self.glass_height)):
            tile = QFrame()
            tile.setObjectName("tile")
            tile_layout = QVBoxLayout(tile)
            tile_layout.setContentsMargins(8, 7, 8, 7)
            tile_layout.setSpacing(1)
            tile_layout.addWidget(label(title, "muted"))
            tile_layout.addWidget(value)
            heights.addWidget(tile, 1)
        layout.addLayout(heights)
        return frame

    def _session_card(self):
        frame, layout = card()
        layout.setSpacing(9)
        layout.addWidget(label("Session", "heading"))

        status = QHBoxLayout()
        status.setSpacing(8)
        self.status_dot = QLabel()
        self.status_dot.setFixedSize(8, 8)
        self.connect_status = label("", "status")
        self.connect_status.setWordWrap(True)
        status.addWidget(self.status_dot)
        status.addWidget(self.connect_status, 1)
        layout.addLayout(status)
        self._set_status("Ready")
        layout.addSpacing(6)

        self.preview_rate = label("—", "metric")
        self.analyzed_rate = label("—", "metric")
        self.update_rate = label("—", "metric")
        self.median_latency = label("—", "metric")
        self.p95_latency = label("—", "metric")
        for caption, value in (
            ("Preview", self.preview_rate), ("Analyzed", self.analyzed_rate),
            ("Valid updates", self.update_rate),
            ("Median latency", self.median_latency), ("95th percentile", self.p95_latency),
        ):
            row = QHBoxLayout()
            row.addWidget(label(caption, "muted"))
            row.addStretch()
            row.addWidget(value)
            layout.addLayout(row)
        layout.addStretch()
        return frame

    def _set_status(self, message, color="#8b837b"):
        headline = message.splitlines()[0] if message else ""
        self.connect_status.setText(headline if len(headline) <= 95 else headline[:94] + "…")
        self.connect_status.setToolTip(message)
        style = f"background: {color}; border-radius: 4px;"
        if self.status_dot.styleSheet() != style:
            self.status_dot.setStyleSheet(style)

    def set_running(self, running):
        for widget in (self.open_button, self.diagnostics, self.device_picker):
            widget.setEnabled(not running)
        camera_available = self.camera.currentIndex() >= 0
        self.camera.setEnabled(not running and camera_available)
        self.camera_button.setEnabled(not running and camera_available and self.recording is not None)
        can_start = camera_available or self.recording is not None
        self.start_button.setEnabled(not running and can_start and self.previous_capture is None)
        self.stop_button.setEnabled(running)
        self.reset_button.setEnabled(False)

    def refresh_cameras(self):
        selected = self.camera.currentData()
        selected_id = bytes(selected.id()) if selected is not None else None
        devices = QMediaDevices.videoInputs()
        counts = Counter(device.description() for device in devices)
        occurrences = Counter()
        preferred = None
        default = 0
        self.camera.clear()

        for index, device in enumerate(devices):
            name = device.description()
            occurrences[name] += 1
            label = f"{name} ({occurrences[name]})" if counts[name] > 1 else name
            self.camera.addItem(label, device)
            if bytes(device.id()) == selected_id:
                preferred = index
            if device.isDefault():
                default = index
        if devices:
            self.camera.setCurrentIndex(default if preferred is None else preferred)

        capture = self.session.capture if self.session is not None else None
        if isinstance(capture, CameraCapture) and not any(
            bytes(device.id()) == capture.device_id for device in devices
        ):
            self.finish(f"{capture.name} was disconnected")
        elif self.session is None:
            self.set_running(False)

    def open_recording(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open recording", filter="Video files (*.mp4 *.avi *.mkv *.mov);;All files (*)")
        if path:
            self.recording = Path(path)
            self.source.setText(self.recording.name)
            self.set_running(False)

    def use_camera(self):
        self.recording = None
        self.source.clear()
        self.set_running(False)

    def start(self):
        if not self.start_button.isEnabled() or self.session is not None:
            return
        if self.recording is None:
            capture = CameraCapture(self.camera.currentData(), self)
        else:
            capture = Capture(self.recording)
        session = LocalSession(capture, self.worker, self.diagnostics.isChecked(), self,
                               device=self.device_picker.currentData())
        self.session = session
        self.live.show_frame(None)
        self.live_resolution.clear()
        self.metrics_since = time.monotonic()
        self.preview_history.clear()
        self.analyzed_history.clear()
        self.valid_history.clear()
        self.update_metrics()
        self.set_running(True)
        session.preview.connect(self.show_preview)
        session.result.connect(self.show_result)
        session.status.connect(self.show_status)
        session.backend.connect(self.show_backend)
        session.finished.connect(self.finish)
        session.start()
        self.metrics_timer.start()

    def stop(self):
        self.finish("")

    def finish(self, error):
        session, self.session = self.session, None
        if session is not None:
            session.stop()
            capture = session.capture
            if not capture.done.is_set():
                self.previous_capture = capture
                self.release_timer.start()
            elif isinstance(capture, CameraCapture):
                capture.deleteLater()
            session.deleteLater()
        self.update_metrics()
        self.metrics_timer.stop()
        self.compute_device.hide()
        self._set_status(error or "Stopped", "#c34632" if error else "#8b837b")
        self.set_running(False)

    def _check_release(self):
        if self.previous_capture.done.is_set():
            capture, self.previous_capture = self.previous_capture, None
            self.release_timer.stop()
            if isinstance(capture, CameraCapture):
                capture.deleteLater()
            self.set_running(False)

    def reset(self):
        if self.session is not None:
            self.session.reset()

    def show_backend(self, provider, device_name, note):
        if provider == GPU_PROVIDER:
            active = device_name or "GPU · DirectML"
            self.compute_device.setToolTip(f"DirectML\n{note}".rstrip())
        else:
            active = device_name or "CPU"
            self.compute_device.setToolTip(note)
        self.compute_device.setText(f"Active: {active}")
        self.compute_device.show()

    def show_status(self, state, reason):
        color = {
            "Measuring": "#398463",
            "Loading models": "#c66432",
            "Finding glass": "#c66432",
            "Measurement unavailable": "#c34632",
            "Inference unavailable": "#c34632",
        }.get(state, "#8b837b")
        self._set_status(f"{state} · {reason}" if reason else state, color)
        self.reset_button.setEnabled(state not in ("Loading models", "Inference unavailable"))

    def show_preview(self, frame):
        self.preview_history.append(time.monotonic())
        self.live.show_frame(frame)
        height, width = frame.image.shape[:2]
        resolution = f"{width} × {height} px"
        if self.live_resolution.text() != resolution:
            self.live_resolution.setText(resolution)

    def show_result(self, frame, payload):
        if frame is not None and payload is not None:
            self.analyzed_history.append(time.monotonic())
        self.analyzed.show_frame(frame, payload)
        water = payload.get("water_height_px") if payload else None
        glass = payload.get("glass_height_px") if payload else None
        self.water_height.setText("— px" if water is None else f"{water} px")
        self.glass_height.setText("— px" if glass is None else f"{glass} px")
        fill = payload.get("fill_pct") if payload else None
        self.fill.setText("—%" if fill is None else f"{fill:.1f}%")
        self.level.setValue(0 if fill is None else round(fill * 10))
        self.reading_capture_ns = frame.capture_ns if fill is not None else None
        self._update_reading_age()
        if fill is not None and self.isVisible():
            self.analyzed.repaint()
            now_ns = time.monotonic_ns()
            self.valid_history.append((now_ns / 1e9, (now_ns - frame.capture_ns) / 1e6))

    def _update_reading_age(self):
        age = 0.0
        if self.reading_capture_ns is not None:
            age = (time.monotonic_ns() - self.reading_capture_ns) / 1e9
        delayed = age >= READING_FRESHNESS_SECONDS
        self.fill_heading.setText("Last reading" if delayed else "Fill level")
        self.reading_age.setText(f"{age:.1f} s ago" if delayed else "")

    def update_metrics(self):
        self._update_reading_age()
        now = time.monotonic()
        cutoff = now - 5
        while self.preview_history and self.preview_history[0] < cutoff:
            self.preview_history.popleft()
        while self.analyzed_history and self.analyzed_history[0] < cutoff:
            self.analyzed_history.popleft()
        while self.valid_history and self.valid_history[0][0] < cutoff:
            self.valid_history.popleft()
        period = max(0.1, min(5.0, now - self.metrics_since))
        preview = len(self.preview_history) / period
        analyzed = len(self.analyzed_history) / period
        valid = len(self.valid_history) / period
        self.preview_rate.setText(f"{preview:.1f} FPS")
        self.analyzed_rate.setText(f"{analyzed:.1f} FPS")
        self.update_rate.setText(f"{valid:.1f}/s")
        if self.valid_history:
            median, p95 = np.percentile([sample[1] for sample in self.valid_history], [50, 95])
            self.median_latency.setText(f"{median:.0f} ms")
            self.p95_latency.setText(f"{p95:.0f} ms")
        else:
            self.median_latency.setText("—")
            self.p95_latency.setText("—")

    def closeEvent(self, event):
        self.stop()
        self.worker.close()
        super().closeEvent(event)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, help="Preselect a video or numbered JPEG directory")
    parser.add_argument("--verify-offline", type=Path, metavar="REPORT",
                        help="Run the packaged model reference and write a JSON report")
    args = parser.parse_args()
    if args.verify_offline:
        raise SystemExit(verify_reference(args.verify_offline))
    if sys.platform == "win32":
        from ctypes import windll
        windll.shell32.SetCurrentProcessExplicitAppUserModelID("PickAndPour.LiquidLevel")
    app = QApplication([])
    app.setApplicationName("Pick & Pour")
    apply_theme(app)
    window = Window(args.replay)
    window.show()
    raise SystemExit(app.exec())


if __name__ == "__main__":
    main()
