"""Verify the video-10 reference directly and after the WebSocket JPEG round trip."""

import argparse
import json
from pathlib import Path

import cv2

from .decode import decode_jpeg
from .inference import STABLE_FRAMES
from .models import RUNTIME, Models, model_arguments
from .protocol import JPEG_QUALITY, encode_frame, unpack_frame


DEFAULT_SEQUENCE = RUNTIME / "reference"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_arguments(parser)
    parser.add_argument("--sequence", type=Path, default=DEFAULT_SEQUENCE)
    parser.add_argument("--jpeg-quality", type=int, choices=range(1, 101), default=JPEG_QUALITY)
    args = parser.parse_args()
    models = Models(args.translab, args.translab_config, args.unet, args.device)
    frames = [cv2.imread(str(args.sequence / name), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
              for name in ("empty_cup_0.jpg", "rgb_90.jpg")]
    if any(frame is None for frame in frames):
        parser.error(f"Expected empty_cup_0.jpg and rgb_90.jpg in {args.sequence}")

    def measure(empty, full):
        pour = models.new_pour()
        for _ in range(STABLE_FRAMES):
            pour.analyze(empty)
        return pour.analyze(full)[0]

    direct = measure(*frames)
    transported = measure(*[
        decode_jpeg(unpack_frame(encode_frame(index, 0, frame, args.jpeg_quality))[2])
        for index, frame in enumerate(frames)
    ])
    print(json.dumps({"direct": direct, "jpeg": transported}, indent=2))
    expected = ((190, 419), 399, 174)
    crop = direct["crop"]
    if crop is None or ((crop[2] - crop[0], crop[3] - crop[1]),
                        direct["glass_height_px"], direct["water_height_px"]) != expected:
        raise SystemExit("Direct inference differs from the recorded video-10 reference")
    if transported["status"] != "measuring":
        raise SystemExit("JPEG inference did not produce a valid measurement")


if __name__ == "__main__":
    main()
