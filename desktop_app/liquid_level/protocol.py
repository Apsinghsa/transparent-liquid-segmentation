"""Shared frame format. Frame IDs and monotonic timestamps are unsigned 64-bit integers."""

import base64
import struct

import cv2
import numpy as np


HEADER = struct.Struct("!QQ")
MAX_JPEG_BYTES = 8 * 1024 * 1024
MAX_MESSAGE_BYTES = HEADER.size + MAX_JPEG_BYTES
MAX_PIXELS = 3840 * 2160
JPEG_QUALITY = 95
MAX_CONTROL_BYTES = 1024


def encode_frame(frame_id, capture_ns, frame, quality=JPEG_QUALITY):
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok or encoded.nbytes > MAX_JPEG_BYTES:
        raise ValueError("JPEG encoding failed or exceeded the size limit")
    return HEADER.pack(frame_id, capture_ns) + encoded.tobytes()


def unpack_frame(message):
    if not HEADER.size < len(message) <= MAX_MESSAGE_BYTES:
        raise ValueError("Invalid frame message size")
    return (*HEADER.unpack_from(message), memoryview(message)[HEADER.size:])


def encode_masks(masks):
    encoded = {}
    for name, mask in masks.items():
        ok, png = cv2.imencode(".png", mask.astype(np.uint8) * 255)
        if not ok:
            raise ValueError(f"Could not encode {name} mask")
        encoded[name] = base64.b64encode(png).decode("ascii")
    return encoded
