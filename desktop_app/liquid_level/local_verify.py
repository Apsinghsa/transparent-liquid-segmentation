"""Run the packaged model pair on the bundled reference images."""

import json
from pathlib import Path
from time import monotonic

import cv2

from .inference import STABLE_FRAMES
from .local_models import ARTIFACTS, LocalModels


def verify_reference(report_path: Path):
    report = {}
    try:
        start = monotonic()
        models = LocalModels()
        report["load_seconds"] = round(monotonic() - start, 3)
        reference = ARTIFACTS / "reference"
        empty, full = [cv2.imread(str(reference / name)) for name in ("empty_cup_0.jpg", "rgb_90.jpg")]
        if empty is None or full is None:
            raise FileNotFoundError("Missing bundled video-10 reference images")
        pour = models.new_pour()
        start = monotonic()
        for _ in range(STABLE_FRAMES):
            pour.analyze(empty)
        report["acquisition_seconds"] = round(monotonic() - start, 3)
        start = monotonic()
        result, _ = pour.analyze(full)
        report["measurement_seconds"] = round(monotonic() - start, 3)
        report.update(result, backend=models.provider, device_name=models.device_name,
                      backend_note=models.provider_note)
        if (result["status"], result["glass_height_px"], result["water_height_px"],
                result["waterline_y"], result["crop"]) != ("measuring", 399, 174, 419, (388, 184, 578, 603)):
            raise ValueError("The offline measurement differs from the reference")
    except Exception as exc:
        report["error"] = str(exc)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return int("error" in report)
