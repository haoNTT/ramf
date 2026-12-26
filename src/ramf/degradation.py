"""Physically motivated degradation of camera images and LiDAR scans.

All functions take a ``level`` in [0, 1] and return a degraded copy. Images are ``uint8`` arrays in
BGR order, scans are ``(n, 4)`` arrays ``x, y, z, intensity``. OpenCV is needed for images only.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "beam_loss",
    "dense_depth",
    "image_fog",
    "image_motion_blur",
    "image_night",
    "lidar_fog",
    "smooth_level",
]


def smooth_level(frame: int, seed: int, frame_time: float = 0.1, low: float = 0.2, high: float = 1.0) -> float:
    """Sinusoidal degradation level with a period between 12 and 25 s, drawn from ``seed``."""
    rng = np.random.RandomState(1000 + seed)
    phase, period = rng.uniform(0, 2 * np.pi), rng.uniform(12, 25)
    mean, amplitude = (low + high) / 2, (high - low) / 2
    return mean + amplitude * np.sin(2 * np.pi * frame * frame_time / period + phase)


def image_fog(image: np.ndarray, depth: np.ndarray, level: float, extinction: float = 0.10, airlight: float = 215.0):
    """Atmospheric scattering. ``depth`` is a dense metric depth map, see :func:`dense_depth`."""
    t = np.exp(-extinction * level * depth)[..., None]
    return (image * t + airlight * (1 - t)).astype(np.uint8)


def image_night(image: np.ndarray, level: float, rng: np.random.Generator, attenuation: float = 5.2):
    """Reduced exposure in linear light with shot noise and read noise."""
    linear = (np.arange(256) / 255.0) ** 2.2 * np.exp(-attenuation * level)
    light = linear.astype(np.float32)[image]
    noise = rng.standard_normal((image.shape[0], image.shape[1], 3), dtype=np.float32)
    light = light + noise * np.sqrt(light * 4e-4 + 1.0e-5)
    return (np.clip(light, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)


def image_motion_blur(image: np.ndarray, level: float, angle: float = 12.0, max_length: int = 39):
    """Directional blur with a kernel of 5 to ``max_length`` pixels."""
    import cv2

    k = int(5 + (max_length - 5) * level) | 1
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2] = 1.0 / k
    kernel = cv2.warpAffine(kernel, cv2.getRotationMatrix2D((k // 2, k // 2), angle, 1), (k, k))
    return cv2.filter2D(image, -1, kernel / kernel.sum())


def dense_depth(uv: np.ndarray, depth: np.ndarray, shape: tuple[int, int], sky: float = 80.0) -> np.ndarray:
    """Dense depth map from projected LiDAR points by nearest-neighbour filling at quarter resolution."""
    import cv2

    h, w = shape[0] // 4 + 1, shape[1] // 4 + 1
    cell, order = (uv / 4).astype(int), np.argsort(-depth)
    cell, depth = cell[order], depth[order]  # near points overwrite far points
    sparse = np.zeros((h, w), np.float32)
    sparse[cell[:, 1], cell[:, 0]] = depth
    mask = (sparse == 0).astype(np.uint8)
    _, label = cv2.distanceTransformWithLabels(mask, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    known = sparse > 0
    table = np.zeros(label.max() + 1, np.float32)
    table[label[known]] = sparse[known]
    filled = table[label]
    filled[: np.argmax(known.any(1))] = sky
    return cv2.resize(cv2.GaussianBlur(filled, (0, 0), 1.5), (shape[1], shape[0]))


def lidar_fog(
    points: np.ndarray,
    level: float,
    rng: np.random.Generator,
    extinction: float = 0.10,
    noise_floor: float = 2e-5,
    backscatter: float = 0.10,
):
    """Two-way attenuation. Lost returns disappear or turn into near-field backscatter."""
    points = points.copy()
    distance = np.linalg.norm(points[:, :3], axis=1)
    attenuation = np.exp(-2 * extinction * level * distance)
    power = (points[:, 3] + 0.05) * attenuation / np.maximum(distance, 1) ** 2
    lost = power * rng.lognormal(0, 0.3, len(points)) < noise_floor
    scattered = lost & (rng.random(len(points)) < backscatter * level)
    near = np.minimum(1.5 + rng.gamma(2.0, 1.5, len(points)), distance)
    points[scattered, :3] *= (near / distance)[scattered, None]
    points[:, 3] *= attenuation
    points[scattered, 3] = 0.02 * rng.random(scattered.sum())
    return points[~lost | scattered]


def beam_loss(
    points: np.ndarray,
    level: float,
    rng: np.random.Generator,
    pattern_seed: int = 0,
    beams: int = 64,
    elevation: tuple[float, float] = (-24.9, 2.0),
    max_beam_loss: float = 0.88,
    max_return_loss: float = 0.15,
):
    """Loss of whole beams in a fixed random order, plus random loss of single returns."""
    angle = np.degrees(np.arctan2(points[:, 2], np.hypot(points[:, 0], points[:, 1])))
    ring = (angle - elevation[0]) / (elevation[1] - elevation[0]) * (beams - 1)
    ring = np.clip(ring.round(), 0, beams - 1).astype(int)
    order = np.random.RandomState(pattern_seed).rand(beams)
    keep = (order[ring] > max_beam_loss * level) & (rng.random(len(points)) > max_return_loss * level)
    return points[keep]
