"""Box and camera geometry. Boxes are ``x, y, z, w, l, h, yaw`` with the bottom centre as reference."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["Projection", "box_corners", "image_ioa", "image_iou", "project_boxes"]

_UNIT = np.array(
    [
        [-0.5, -0.5, 0],
        [-0.5, -0.5, 1],
        [-0.5, 0.5, 1],
        [-0.5, 0.5, 0],
        [0.5, -0.5, 0],
        [0.5, -0.5, 1],
        [0.5, 0.5, 1],
        [0.5, 0.5, 0],
    ]
)


@dataclass
class Projection:
    """Pinhole camera together with the rigid transform from the LiDAR frame to the camera frame."""

    camera_matrix: np.ndarray  #: (3, 4)
    lidar_to_camera: np.ndarray  #: (4, 4)

    def __post_init__(self):
        self._matrix = self.camera_matrix @ self.lidar_to_camera
        self._inverse = np.linalg.inv(self.lidar_to_camera)
        self.focal = self.camera_matrix[0, 0]
        self.cx, self.cy = self.camera_matrix[0, 2], self.camera_matrix[1, 2]

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Image coordinates and depth of LiDAR points."""
        h = points @ self._matrix[:, :3].T + self._matrix[:, 3]
        return h[:, :2] / np.maximum(h[:, 2:3], 1e-3), h[:, 2]

    def to_lidar(self, points: np.ndarray) -> np.ndarray:
        return points @ self._inverse[:3, :3].T + self._inverse[:3, 3]


def box_corners(boxes: np.ndarray) -> np.ndarray:
    """(n, 8, 3) corners in the LiDAR frame."""
    c = _UNIT[None] * boxes[:, None, 3:6]
    s, k = np.sin(boxes[:, 6])[:, None], np.cos(boxes[:, 6])[:, None]
    x, y = c[..., 0] * k + c[..., 1] * s, -c[..., 0] * s + c[..., 1] * k
    return np.stack([x, y, c[..., 2]], -1) + boxes[:, None, :3]


def project_boxes(boxes: np.ndarray, projection: Projection, shape: tuple[int, int]) -> np.ndarray:
    """Axis-aligned image boxes ``x1, y1, x2, y2`` of 3D boxes, clipped to the image."""
    if len(boxes) == 0:
        return np.zeros((0, 4))
    uv = projection.project(box_corners(boxes).reshape(-1, 3))[0].reshape(-1, 8, 2)
    r = np.c_[uv.min(1), uv.max(1)]
    r[:, [0, 2]] = r[:, [0, 2]].clip(0, shape[1] - 1)
    r[:, [1, 3]] = r[:, [1, 3]].clip(0, shape[0] - 1)
    return r


def _intersection(a, b):
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    wh = (rb - lt).clip(0)
    return wh[..., 0] * wh[..., 1]


def _area(a):
    return (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])


def image_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise intersection over union."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    i = _intersection(a, b)
    return i / np.maximum(_area(a)[:, None] + _area(b)[None] - i, 1e-6)


def image_ioa(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise intersection over the area of ``a``."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    return _intersection(a, b) / np.maximum(_area(a), 1e-6)[:, None]
