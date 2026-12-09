"""Read camera or replay frames on a worker with a single latest-frame slot."""

from dataclasses import dataclass
from pathlib import Path
from threading import Event, Lock, Thread
import math
import time

import cv2
import numpy as np


@dataclass(frozen=True)
class Frame:
    id: int
    capture_ns: int
    image: np.ndarray


class Capture:
    def __init__(self, source: int | Path):
        self.source = source
        self.stopping = Event()
        self.ready = Event()
        self.done = Event()
        self.lock = Lock()
        self.error = None
        self._latest = None
        self.thread = Thread(target=self._run, name="capture", daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stopping.set()
        self.ready.set()

    def latest(self):
        with self.lock:
            return self._latest

    def _publish(self, frame_id, image):
        frame = Frame(frame_id, time.monotonic_ns(), image)
        with self.lock:
            self._latest = frame

    def _read_images(self, path):
        frames = sorted(
            (image for image in path.glob("rgb_*.jpg") if image.stem[4:].isdigit()),
            key=lambda image: int(image.stem[4:]),
        )
        if not frames:
            raise ValueError("Image sequence needs rgb_<number>.jpg frames")
        empty = path / "empty_cup_0.jpg"
        if empty.is_file():
            # Hold the empty glass at the start so remote acquisition has time to lock.
            frames = [empty] * 90 + frames
        deadline = time.monotonic()
        last_path, image = None, None
        for frame_id, frame in enumerate(frames):
            if self.stopping.is_set():
                return
            if frame != last_path:
                image = cv2.imread(str(frame))
                if image is None:
                    raise ValueError(f"Could not read {frame.name}")
                last_path = frame
            self._publish(frame_id, image)
            deadline += 1 / 30
            self.stopping.wait(max(0, deadline - time.monotonic()))

    def _read_video(self):
        camera = isinstance(self.source, int)
        device = cv2.VideoCapture(self.source if camera else str(self.source))
        try:
            if not device.isOpened():
                raise ValueError(f"Could not open {self.source}")
            if camera:
                device.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            fps = device.get(cv2.CAP_PROP_FPS)
            period = 1 / fps if math.isfinite(fps) and fps > 0 else 1 / 30
            frame_id = 0
            deadline = time.monotonic()
            while not self.stopping.is_set():
                ok, image = device.read()
                if not ok:
                    if camera or frame_id == 0:
                        raise ValueError("Could not read a frame from the source")
                    return
                self._publish(frame_id, image)
                frame_id += 1
                if not camera:
                    deadline += period
                    self.stopping.wait(max(0, deadline - time.monotonic()))
        finally:
            device.release()

    def _run(self):
        try:
            if not isinstance(self.source, int):
                self.ready.wait()
            if self.stopping.is_set():
                return
            if isinstance(self.source, Path) and self.source.is_dir():
                self._read_images(self.source)
            else:
                self._read_video()
        except (ValueError, OSError, cv2.error) as exc:
            self.error = str(exc)
        finally:
            self.done.set()
