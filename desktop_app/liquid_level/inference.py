"""Liquid-level geometry and per-pour state, independent of the UI and transport."""

from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np


LIQUID_SIZE = (150, 300)
PADDING = 10
STABLE_FRAMES = 3
MIN_SUPPORT = 15
LINE_TOLERANCE = 5
MIN_INLIER_FRACTION = 0.60

MaskPredictor = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Glass:
    crop: tuple[int, int, int, int]
    outline: list[list[int]]
    rim: int
    base: int


def locate_glass(mask: np.ndarray) -> Glass | None:
    height, width = mask.shape
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    ranked = sorted(contours, key=cv2.contourArea, reverse=True)
    if not ranked:
        return None
    area = cv2.contourArea(ranked[0])
    if area < 0.002 * width * height or area > 0.8 * width * height:
        return None
    if len(ranked) > 1 and cv2.contourArea(ranked[1]) >= 0.6 * area:
        return None

    corners = cv2.boxPoints(cv2.minAreaRect(ranked[0])).astype(int)
    left, rim = map(int, corners.min(axis=0))
    right, base = map(int, corners.max(axis=0))
    if left <= 0 or right >= width - 1 or rim <= 0 or base >= height - 1:
        return None
    if right - left < 12 or base - rim < 24:
        return None
    crop = (max(0, left - PADDING), max(0, rim - PADDING),
            min(width, right + PADDING), min(height, base + PADDING))
    return Glass(crop, corners.tolist(), rim, base)


def waterline(mask: np.ndarray) -> float | None:
    """Return the median first liquid row in covered columns of the central third."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if count == 1:
        return None
    largest = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    width = mask.shape[1]
    center = labels[:, width // 3:2 * width // 3] == largest
    covered = center.any(axis=0)
    if covered.sum() < MIN_SUPPORT:
        return None
    edges = center[:, covered].argmax(axis=0)
    median = float(np.median(edges))
    # An incoming stream or reflection can produce a jagged top edge across the glass.
    inliers = np.count_nonzero(np.abs(edges - median) <= LINE_TOLERANCE)
    if inliers < max(MIN_SUPPORT, MIN_INLIER_FRACTION * edges.size):
        return None
    return median


class Pour:
    def __init__(self, glass_mask: MaskPredictor, liquid_mask: MaskPredictor, diagnostics=False):
        self.glass_mask = glass_mask
        self.liquid_mask = liquid_mask
        self.diagnostics = diagnostics
        self.reset()

    def reset(self):
        self.dimensions = None
        self.glass = None
        self.candidate = None
        self.stable_count = 0
        self.locked_mask = None

    def _acquire(self, frame):
        mask = self.glass_mask(frame)
        candidate = locate_glass(mask)
        if candidate is None:
            self.candidate = None
            self.stable_count = 0
            return mask

        if self.candidate is not None:
            tolerance = max(4, round(0.02 * (candidate.base - candidate.rim)))
            bounds = (*candidate.crop, candidate.rim, candidate.base)
            anchor = (*self.candidate.crop, self.candidate.rim, self.candidate.base)
            if max(abs(a - b) for a, b in zip(bounds, anchor)) > tolerance:
                self.candidate = None

        if self.candidate is None:
            self.candidate = candidate
            self.stable_count = 0
        self.stable_count += 1
        if self.stable_count >= STABLE_FRAMES:
            self.glass = candidate
            if self.diagnostics:
                self.locked_mask = mask
        return mask

    def analyze(self, frame: np.ndarray) -> tuple[dict, dict[str, np.ndarray]]:
        height, width = frame.shape[:2]
        if self.dimensions != (width, height):
            self.reset()
            self.dimensions = (width, height)

        result = {
            "status": "finding_glass", "reason": None, "width": width, "height": height,
            "crop": None, "outline": None, "glass_rim_y": None, "glass_base_y": None,
            "glass_height_px": None, "waterline_y": None, "water_height_px": None,
            "fill_pct": None,
        }
        masks = {}
        if self.glass is None:
            candidate_mask = self._acquire(frame)
            if self.glass is None:
                if self.diagnostics:
                    masks["glass"] = candidate_mask
                return result, masks

        glass = self.glass
        left, top, right, bottom = glass.crop
        mask = self.liquid_mask(frame[top:bottom, left:right])
        if self.diagnostics:
            masks = {"glass": self.locked_mask, "liquid": mask}

        row = waterline(mask)
        result.update(
            status="unavailable", reason="Insufficient liquid mask support",
            crop=glass.crop, outline=glass.outline, glass_rim_y=glass.rim,
            glass_base_y=glass.base, glass_height_px=glass.base - glass.rim,
        )
        if row is None:
            return result, masks

        original_y = top + (row + 0.5) * (bottom - top) / mask.shape[0] - 0.5
        if not glass.rim <= original_y <= glass.base:
            result["reason"] = "Waterline falls outside the glass"
            return result, masks

        original_y = round(original_y)
        water_height = glass.base - original_y
        result.update(
            status="measuring", reason=None, waterline_y=original_y,
            water_height_px=water_height, fill_pct=100 * water_height / result["glass_height_px"],
        )
        return result, masks
