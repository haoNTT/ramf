"""CPU inference for the PointPillars implementation of https://github.com/zhulf0804/PointPillars (MIT).

The network definition and the public KITTI checkpoint are loaded from a local clone. The compiled
operators of that repository are not needed: voxelization and non-maximum suppression are
implemented here in NumPy and OpenCV.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import torch

__all__ = ["PointPillarsDetector"]

_VOXEL, _X0, _Y0 = 0.16, 0.0, -39.68
_COLUMNS, _ROWS = 432, 496
_EMPTY = np.zeros((0, 9), np.float32)


def _limit_period(value, offset=0.5, period=np.pi):
    return value - torch.floor(value / period + offset) * period


def _load_modules(repository: Path):
    """Import the two model files without the package, whose import needs compiled operators."""
    package = repository / "pointpillars"
    stubs = {
        "pointpillars": {},
        "pointpillars.ops": dict(Voxelization=object, nms_cuda=None),
        "pointpillars.utils": dict(limit_period=_limit_period, iou2d_nearest=None),
        "pointpillars.model": {},
    }
    for name, content in stubs.items():
        module = types.ModuleType(name)
        module.__dict__.update(content)
        module.__path__ = [str(package / name.partition(".")[2])]
        sys.modules[name] = module
    loaded = []
    for name in ("anchors", "pointpillars"):
        full = f"pointpillars.model.{name}"
        spec = importlib.util.spec_from_file_location(full, package / "model" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[full] = module
        spec.loader.exec_module(module)
        loaded.append(module)
    return loaded


def pillarize(points: np.ndarray, max_points: int = 32):
    """Group points into pillars. Returns points, pillar coordinates and point counts."""
    p = points[(points[:, 2] > -3) & (points[:, 2] < 1)]
    ix = ((p[:, 0] - _X0) / _VOXEL).astype(np.int64)
    iy = ((p[:, 1] - _Y0) / _VOXEL).astype(np.int64)
    ok = (ix >= 0) & (ix < _COLUMNS) & (iy >= 0) & (iy < _ROWS)
    p, key = p[ok], ix[ok] * _ROWS + iy[ok]
    order = np.argsort(key, kind="stable")
    p, key = p[order], key[order]
    pillars, start, count = np.unique(key, return_index=True, return_counts=True)
    rank = np.arange(len(key)) - np.repeat(start, count)
    owner = np.repeat(np.arange(len(pillars)), count)
    keep = rank < max_points
    grid = np.zeros((len(pillars), max_points, 4), np.float32)
    grid[owner[keep], rank[keep]] = p[keep]
    cells = np.stack([pillars // _ROWS, pillars % _ROWS, np.zeros_like(pillars)], 1)
    cells = np.concatenate([np.zeros((len(pillars), 1), np.int64), cells], 1)
    return torch.from_numpy(grid), torch.from_numpy(cells), torch.from_numpy(np.minimum(count, max_points))


def rotated_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Bird's-eye-view overlap of two boxes ``x, y, z, w, l, h, yaw``."""
    import cv2

    rect = [((q[0], q[1]), (q[3], q[4]), -np.degrees(q[6])) for q in (a, b)]
    kind, region = cv2.rotatedRectangleIntersection(*rect)
    if kind == 0 or region is None:
        return 0.0
    i = cv2.contourArea(cv2.convexHull(region))
    return i / (a[3] * a[4] + b[3] * b[4] - i)


class PointPillarsDetector:
    """Returns ``class, score, x, y, z, w, l, h, yaw``. Classes: pedestrian, cyclist, car."""

    def __init__(self, repository: str | Path, checkpoint: str = "pretrained/epoch_160.pth", min_score: float = 0.05):
        repository = Path(repository)
        self._anchors, net = _load_modules(repository)
        self.min_score = min_score
        limits = [0, -39.68, -3, 69.12, 39.68, 1]
        self.encoder = net.PillarEncoder([_VOXEL, _VOXEL, 4], limits, 9, 64)
        self.backbone = net.Backbone(64, [64, 128, 256], [3, 5, 5])
        self.neck = net.Neck([64, 128, 256], [1, 2, 4], [128] * 3)
        self.head = net.Head(384, 6, 3)
        state = torch.load(repository / checkpoint, map_location="cpu", weights_only=True)
        parts = dict(pillar_encoder=self.encoder, backbone=self.backbone, neck=self.neck, head=self.head)
        for name, module in parts.items():
            prefix = name + "."
            module.load_state_dict({k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)})
            module.eval()
        for module in (self.backbone, self.neck, self.head):
            module.to(memory_format=torch.channels_last)
        ranges = [[0, -39.68, z, 69.12, 39.68, z] for z in (-0.6, -0.6, -1.78)]
        sizes = [[0.6, 0.8, 1.73], [0.6, 1.76, 1.73], [1.6, 3.9, 1.56]]
        generator = self._anchors.Anchors(ranges, sizes, [0, 1.57])
        self.anchors = generator.get_multi_anchors(torch.tensor([_ROWS // 2, _COLUMNS // 2])).reshape(-1, 7)

    @torch.no_grad()
    def __call__(self, points: np.ndarray, candidates: int = 200) -> np.ndarray:
        if len(points) < 50:
            return _EMPTY
        grid, cells, count = pillarize(points)
        if len(grid) < 5:
            return _EMPTY
        x = self.encoder(grid, cells[:, :3], count).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            score, box, direction = self.head(self.neck(self.backbone(x)))
        score = torch.sigmoid(_flatten(score, 3))
        box, direction = _flatten(box, 7), _flatten(direction, 2)
        top = score.max(1)[0].topk(candidates)[1]
        score, direction = score[top], direction[top].max(1)[1]
        box = self._anchors.anchors2bboxes(self.anchors[top], box[top])
        return self._suppress(score, box, direction)

    def _suppress(self, score, box, direction) -> np.ndarray:
        out = []
        for c in range(score.shape[1]):
            order = torch.argsort(-score[:, c])
            kept: list[np.ndarray] = []
            for j in order[score[order, c] > self.min_score].numpy():
                b = box[j].numpy()
                if any(np.hypot(*(b[:2] - q[:2])) <= 6 and rotated_iou(b, q) > 0.01 for q in kept):
                    continue
                kept.append(b)
                yaw = float(_limit_period(box[j, 6], 1, np.pi) + (1 - direction[j]) * np.pi)
                out.append([c, float(score[j, c]), *b[:6], yaw])
        return np.array(out, np.float32).reshape(-1, 9)


def _flatten(x: torch.Tensor, width: int) -> torch.Tensor:
    return x.float()[0].permute(1, 2, 0).reshape(-1, width)
