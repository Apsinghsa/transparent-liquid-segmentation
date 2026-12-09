"""The local worker skips stale frames and discards results after a reset."""

import os
from pathlib import Path
from threading import Event
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PySide6.QtWidgets import QApplication

from liquid_level.capture import Frame
from liquid_level.desktop import Window
from liquid_level.local_models import CPU_PROVIDER, GPU_PROVIDER
from liquid_level.local_session import LocalSession, LocalWorker
from liquid_level.windows_adapters import Adapter


class CaptureStub:
    def __init__(self):
        self.ready = Event()
        self.done = Event()
        self.error = None
        self.frame = None

    def start(self):
        pass

    def stop(self):
        pass

    def latest(self):
        return self.frame


class ModelsStub:
    provider = "CPUExecutionProvider"
    device_name = ""
    provider_note = ""

    def __init__(self):
        self.started = Event()
        self.release = Event()
        self.analyzed = []
        self.pours = 0

    def new_pour(self, _diagnostics):
        self.pours += 1
        return self

    def analyze(self, image):
        self.analyzed.append(int(image[0, 0, 0]))
        self.started.set()
        if not self.release.wait(5):
            raise RuntimeError("Test did not release the inference worker")
        return {"status": "finding_glass", "reason": None}, {}


class LocalSessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        cls.app = QApplication.instance() or QApplication([])

    def test_device_picker_changes_the_model_pair_between_sessions(self):
        intel = Adapter(0, "Intel UHD Graphics", 0x8086, 128 << 20, (10, 0))
        nvidia = Adapter(1, "NVIDIA GeForce RTX 4070", 0x10DE, 12 << 30, (20, 0))
        cpu_name = "CPU · AMD Ryzen 7"
        with patch("liquid_level.desktop.windows_adapters", return_value=[intel, nvidia]), \
                patch("liquid_level.desktop.cpu_name", return_value=cpu_name):
            window = Window(Path("test.mp4"))
        picker = window.device_picker
        self.assertEqual([picker.itemText(i) for i in range(picker.count())], [
            "Auto", intel.name, nvidia.name, cpu_name,
        ])
        self.assertIsNone(picker.currentData())

        gpu_models = Mock(provider=GPU_PROVIDER, device_name=intel.name, provider_note="")
        cpu_models = Mock(provider=CPU_PROVIDER, device_name=cpu_name, provider_note="")
        load = Mock(side_effect=[gpu_models, cpu_models])
        window.worker.load_models = load

        capture = CaptureStub()
        try:
            with patch("liquid_level.desktop.Capture", return_value=capture):
                for index, selection, device_name in [(1, intel, intel.name), (3, CPU_PROVIDER, cpu_name)]:
                    capture.done.clear()
                    picker.setCurrentIndex(index)
                    window.start()
                    self.assertFalse(picker.isEnabled())
                    window.session.loading.result(2)
                    window.session._tick()
                    load.assert_called_with(device=selection)
                    self.assertEqual(window.compute_device.text(), f"Active: {device_name}")
                    capture.done.set()
                    window.stop()
                    self.assertTrue(picker.isEnabled())
            self.assertEqual(load.call_count, 2)
        finally:
            window.close()

    def test_reset_drops_inflight_result_and_uses_the_latest_frame(self):
        capture = CaptureStub()
        models = ModelsStub()
        worker = LocalWorker(lambda: models)
        session = LocalSession(capture, worker)
        results = []
        session.result.connect(lambda frame, _: results.append(frame.id) if frame is not None else None)

        def publish(frame_id):
            capture.frame = Frame(frame_id, time.monotonic_ns(), np.full((24, 24, 3), frame_id, dtype=np.uint8))
            session._tick()

        try:
            session.start()
            session.loading.result(2)
            publish(0)
            self.assertTrue(models.started.wait(2))
            stale = session.pending[2]
            session.reset()
            publish(1)
            publish(2)
            self.assertIs(session.pending[2], stale)
            models.release.set()
            stale.result(2)
            session._tick()
            session.pending[2].result(2)
            session._tick()
            self.assertEqual(models.analyzed, [0, 2])
            self.assertEqual(models.pours, 2)
            self.assertEqual(results, [2])
        finally:
            models.release.set()
            session.stop()
            worker.executor.shutdown(wait=True, cancel_futures=True)


    def test_slow_analysis_keeps_its_analyzed_frame_and_labels_the_reading(self):
        capture = CaptureStub()
        worker = LocalWorker(ModelsStub)
        session = LocalSession(capture, worker)
        window = Window()
        session.result.connect(window.show_result)
        frame = Frame(0, time.monotonic_ns() - 2_000_000_000, np.zeros((24, 24, 3), dtype=np.uint8))
        try:
            session._show_result(frame, {
                "status": "measuring", "reason": None, "fill_pct": 43.6,
                "glass_height_px": 399, "water_height_px": 174,
            })
            session._tick()
            self.assertFalse(window.analyzed.image.isNull())
            self.assertEqual(window.fill.text(), "43.6%")
            self.assertEqual(window.fill_heading.text(), "Last reading")
            self.assertIn("s ago", window.reading_age.text())
        finally:
            window.close()
            worker.close()

    def test_finding_glass_keeps_the_completed_frame_until_reset(self):
        capture = CaptureStub()
        worker = LocalWorker(ModelsStub)
        session = LocalSession(capture, worker)
        window = Window()
        session.result.connect(window.show_result)
        frame = Frame(0, time.monotonic_ns() - 2_000_000_000, np.zeros((24, 24, 3), dtype=np.uint8))
        try:
            session._show_result(frame, {"status": "finding_glass", "reason": None})
            session._tick()
            self.assertFalse(window.analyzed.image.isNull())
            self.assertEqual(window.fill.text(), "—%")
            self.assertEqual(window.reading_age.text(), "")
            session._reset_pour(0)
            self.assertTrue(window.analyzed.image.isNull())
        finally:
            window.close()
            worker.close()

    def test_analyzed_fps_counts_each_result_even_without_a_fill_reading(self):
        window = Window()
        window.metrics_since = 90.0
        image = np.zeros((24, 24, 3), dtype=np.uint8)
        try:
            with patch("liquid_level.desktop.time.monotonic", return_value=100.0) as clock:
                for frame_id in range(3):
                    window.show_preview(Frame(frame_id, 100_000_000_000, image))
                for frame_id in (0, 2):
                    window.show_result(Frame(frame_id, 100_000_000_000, image), {
                        "status": "finding_glass", "reason": None,
                    })
                window.show_result(None, None)
                window.update_metrics()
                self.assertEqual(window.preview_rate.text(), "0.6 FPS")
                self.assertEqual(window.analyzed_rate.text(), "0.4 FPS")
                self.assertEqual(window.update_rate.text(), "0.0/s")

                clock.return_value = 106.0
                window.update_metrics()
                self.assertEqual(window.analyzed_rate.text(), "0.0 FPS")
        finally:
            window.close()
