"""Regression coverage for camera identity and the camera frame format."""

from dataclasses import dataclass
import os
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication

from liquid_level.camera import bgr_array
from liquid_level.desktop import QMediaDevices, Window


@dataclass
class Device:
    device_id: bytes
    name: str
    default: bool = False

    def id(self):
        return self.device_id

    def description(self):
        return self.name

    def isDefault(self):
        return self.default


class NamedCameraTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        cls.app = QApplication.instance() or QApplication([])

    def test_preserves_the_selected_device_when_the_list_changes(self):
        internal = Device(b"internal", "Laptop Camera", True)
        usb_one = Device(b"usb-1", "USB Camera")
        usb_two = Device(b"usb-2", "USB Camera")
        with patch.object(QMediaDevices, "videoInputs", return_value=[usb_one, internal, usb_two]) as devices:
            window = Window()
            try:
                self.assertEqual(window.camera.currentData().id(), b"internal")
                self.assertEqual(window.camera.itemText(0), "USB Camera (1)")
                self.assertEqual(window.camera.itemText(2), "USB Camera (2)")
                window.camera.setCurrentIndex(2)
                devices.return_value = [usb_two, usb_one, internal]
                window.refresh_cameras()
                self.assertEqual(window.camera.currentData().id(), b"usb-2")
                devices.return_value = []
                window.refresh_cameras()
                self.assertFalse(window.start_button.isEnabled())
            finally:
                window.close()

    def test_removes_qimage_row_padding_and_preserves_bgr_values(self):
        image = QImage(1, 2, QImage.Format.Format_RGB888)
        image.setPixelColor(0, 0, QColor("red"))
        image.setPixelColor(0, 1, QColor("blue"))
        expected = np.array([[[0, 0, 255]], [[255, 0, 0]]], dtype=np.uint8)
        np.testing.assert_array_equal(bgr_array(image), expected)
