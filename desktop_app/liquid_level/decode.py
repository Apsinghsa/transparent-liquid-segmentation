"""Validate the JPEG dimensions before allocating the decoded frame."""

from io import BytesIO

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from .protocol import MAX_PIXELS


def decode_jpeg(jpeg):
    try:
        with Image.open(BytesIO(jpeg), formats=["JPEG"]) as image:
            width, height = image.size
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid JPEG") from exc
    if (min(width, height) < 24 or width * height > MAX_PIXELS
            or max(width, height) > 4096 or height > 2 * width or width > 6 * height):
        raise ValueError("Unsupported JPEG dimensions")
    frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if frame is None or frame.shape[:2] != (height, width):
        raise ValueError("Invalid JPEG pixels")
    return frame
