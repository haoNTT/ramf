"""COCO-pretrained YOLO model from the ``ultralytics`` package (AGPL-3.0, installed separately)."""

from __future__ import annotations

import numpy as np
import torch

__all__ = ["YoloDetector"]


class YoloDetector:
    """Returns ``x1, y1, x2, y2, score, COCO class`` for road users in a BGR image."""

    CLASSES = (0, 1, 2, 3, 5, 7)

    def __init__(self, weights: str = "yolo11s.pt", size: tuple[int, int] = (384, 1248), min_score: float = 0.03):
        from ultralytics import YOLO

        self.model = YOLO(weights).model.fuse().eval().to(memory_format=torch.channels_last)
        self.size, self.min_score = size, min_score

    @torch.no_grad()
    def __call__(self, image: np.ndarray) -> np.ndarray:
        import cv2
        from ultralytics.utils.nms import non_max_suppression

        height, width = self.size
        scale = min(height / image.shape[0], width / image.shape[1])
        canvas = np.full((height, width, 3), 114, np.uint8)
        small = cv2.resize(image, (int(image.shape[1] * scale), int(image.shape[0] * scale)))
        canvas[: small.shape[0], : small.shape[1]] = small
        x = torch.from_numpy(canvas[..., ::-1].transpose(2, 0, 1).copy()).float()[None].div(255)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            y = self.model(x.contiguous(memory_format=torch.channels_last))
        y = (y[0] if isinstance(y, (tuple, list)) else y).float()
        found = non_max_suppression(y, self.min_score, 0.6, classes=list(self.CLASSES))[0].numpy()
        found[:, :4] /= scale
        return found
