"""Cheap statistics that indicate how well a sensor currently works. None of them needs labels."""

from __future__ import annotations

import numpy as np

__all__ = ["IMAGE_STATISTICS", "SCAN_STATISTICS", "image_statistics", "returns_in_regions", "scan_statistics"]

SCAN_STATISTICS = ("log_returns", "mean_intensity", "near_ratio", "range_p90", "active_beams")
IMAGE_STATISTICS = ("brightness", "contrast", "sharpness", "dark_channel", "local_detail", "anisotropy")


def scan_statistics(points: np.ndarray, beams: int = 64, elevation: tuple[float, float] = (-24.9, 2.0)) -> list:
    """Statistics of one LiDAR scan ``x, y, z, intensity``, in the order of ``SCAN_STATISTICS``."""
    if len(points) < 20:
        return [0, 0, 1, 0, 0]
    distance = np.linalg.norm(points[:, :3], axis=1)
    angle = np.degrees(np.arctan2(points[:, 2], np.hypot(points[:, 0], points[:, 1])))
    ring = ((angle - elevation[0]) / (elevation[1] - elevation[0]) * (beams - 1)).round()
    active = len(np.unique(ring)) / beams
    near, far = (distance < 5).mean(), np.percentile(distance, 90) / 70
    return [np.log1p(len(points)) / 10, points[:, 3].mean(), near, far, min(active, 1.2)]


def image_statistics(image: np.ndarray) -> list:
    """Statistics of one BGR image, in the order of ``IMAGE_STATISTICS``."""
    import cv2

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)[60:]
    laplacian, smooth = cv2.Laplacian(gray, cv2.CV_32F), cv2.blur(gray, (3, 3))
    dark = cv2.erode(cv2.resize(image, None, fx=0.25, fy=0.25).min(2)[30:], np.ones((7, 7)))
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0)).mean()
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1)).mean()
    return [
        gray.mean() / 255,
        gray.std() / 255,
        np.log1p(laplacian.var()),
        dark.mean() / 255,
        np.log1p(np.abs(gray.astype(np.float32) - smooth).mean()),
        np.log((gx + 0.5) / (gy + 0.5)),
    ]


def returns_in_regions(uv: np.ndarray, depth: np.ndarray, regions: np.ndarray, shrink: float = 0.2) -> np.ndarray:
    """LiDAR returns inside shrunken image regions that lie at a consistent depth."""
    count = np.zeros(len(regions))
    for i, (x1, y1, x2, y2) in enumerate(regions):
        w, h = shrink * (x2 - x1), shrink * (y2 - y1)
        inside = (uv[:, 0] > x1 + w) & (uv[:, 0] < x2 - w) & (uv[:, 1] > y1 + h) & (uv[:, 1] < y2 - h)
        if inside.any():
            z = depth[inside]
            count[i] = (np.abs(z - np.percentile(z, 30)) < 1.5).sum()
    return count
