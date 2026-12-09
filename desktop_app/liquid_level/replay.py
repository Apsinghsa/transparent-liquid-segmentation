"""Exercise the offline inference session without opening the desktop window."""

import argparse
from pathlib import Path
import time

import numpy as np
from PySide6.QtCore import QCoreApplication, QTimer

from .capture import Capture
from .local_session import LocalSession, LocalWorker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--timeout", type=float, default=120, help="Maximum run time in seconds")
    args = parser.parse_args()
    if not args.recording.exists() or args.timeout <= 0:
        parser.error("Provide an existing recording and a positive timeout")
    app = QCoreApplication([])
    worker = LocalWorker()
    session = LocalSession(Capture(args.recording), worker, args.diagnostics)
    first_capture = None
    last_capture = None
    last_id = 0
    latencies = []
    last_measurement = None

    def preview(frame):
        nonlocal first_capture, last_capture, last_id
        if first_capture is None:
            first_capture = frame.capture_ns
        last_capture = frame.capture_ns
        last_id = frame.id

    def result(frame, payload):
        nonlocal last_measurement
        if payload and payload["status"] == "measuring":
            latencies.append((time.monotonic_ns() - frame.capture_ns) / 1e6)
            last_measurement = payload

    def finish(error):
        session.stop()
        if error:
            print(error)
        if first_capture is not None and last_capture > first_capture:
            seconds = (last_capture - first_capture) / 1e9
            print(f"Capture FPS: {last_id / seconds:.1f}")
            print(f"Valid updates: {len(latencies)} ({len(latencies) / seconds:.1f}/s over replay)")
        if latencies:
            median, p95 = np.percentile(latencies, [50, 95])
            print(f"Capture-to-result latency: median {median:.1f} ms, p95 {p95:.1f} ms")
            print(f"Last result: {last_measurement['fill_pct']:.1f}% fill")
        app.exit(int(bool(error) or not latencies))

    session.preview.connect(preview)
    session.result.connect(result)
    def status_changed(status, reason):
        if reason and status == "Inference unavailable":
            print(f"{status} · {reason}")

    session.status.connect(status_changed)
    session.finished.connect(finish)
    QTimer.singleShot(round(args.timeout * 1000), lambda: finish("Replay timed out"))
    session.start()
    status = app.exec()
    worker.close()
    raise SystemExit(status)


if __name__ == "__main__":
    main()
