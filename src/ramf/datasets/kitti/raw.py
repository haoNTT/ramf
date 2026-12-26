"""Readers for the raw KITTI tracking data: calibration, ego motion, labels, scans and images."""

from __future__ import annotations

import os
import queue
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ...geometry import Projection
from ...pipeline import VEHICLE, VRU, EgoState
from ...risk import CollisionRisk
from .splits import FRAME_STEP, FRAME_TIME, SEQUENCE_LENGTHS, frames_of

_ARCHIVE = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_tracking_{}.zip"
_CLASSES = {"Car": VEHICLE, "Pedestrian": VRU, "Cyclist": VRU}


def load_projection(root: str | Path, sequence: int) -> Projection:
    entries = {}
    for line in Path(root, "calib", f"{sequence:04d}.txt").read_text().splitlines():
        t = line.replace(":", "").split()
        if t:
            entries[t[0]] = np.array(t[1:], float)
    rectify, extrinsic = np.eye(4), np.eye(4)
    rectify[:3, :3] = entries["R_rect"].reshape(3, 3)
    extrinsic[:3] = entries["Tr_velo_cam"].reshape(3, 4)
    return Projection(entries["P2"].reshape(3, 4), rectify @ extrinsic)


class EgoMotion:
    """Planar ego poses of one sequence from the GPS/IMU recordings."""

    def __init__(self, root: str | Path, sequence: int):
        o = np.loadtxt(Path(root, "oxts", f"{sequence:04d}.txt"))
        radius = 6378137.0
        scale = np.cos(np.radians(o[0, 0]))
        x = scale * radius * np.radians(o[:, 1])
        y = scale * radius * np.log(np.tan(np.pi * (90 + o[:, 0]) / 360))
        self.x, self.y = x - x[0], y - y[0]
        self.yaw, self.speed, self.yaw_rate = o[:, 5], o[:, 8], o[:, 19]

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, frame: int) -> EgoState:
        return EgoState(*(float(a[frame]) for a in (self.x, self.y, self.yaw, self.speed, self.yaw_rate)))


@dataclass
class LabelledObject:
    """One annotation line with derived velocity and risk."""

    track: int
    kind: str
    cls: int  #: -1 for classes that are not evaluated
    box: np.ndarray
    occlusion: float
    size: np.ndarray  #: height, width, length
    rotation: float
    position: np.ndarray | None = None  #: (2,) ego frame, None for DontCare regions
    z: float = 0.0
    ignore: bool = True
    risk: float = 0.0


def load_labels(root: str | Path, sequence: int, risk: CollisionRisk | None = None) -> dict[int, list[LabelledObject]]:
    """Objects per frame. Velocity is a line fit to annotated world positions within 0.4 s."""
    risk = risk or CollisionRisk()
    projection, ego = load_projection(root, sequence), EgoMotion(root, sequence)
    frames: dict[int, list[LabelledObject]] = {}
    world: dict[int, dict[int, np.ndarray]] = {}
    for line in Path(root, "label_02", f"{sequence:04d}.txt").read_text().splitlines():
        t = line.split()
        f, v = int(t[0]), np.array(t[3:17], float)
        o = LabelledObject(int(t[1]), t[2], _CLASSES.get(t[2], -1), v[3:7], v[1], v[7:10], v[13])
        if o.kind != "DontCare":
            p = projection.to_lidar(v[10:13][None])[0]
            o.position, o.z = p[:2], p[2]
            too_small = o.box[3] - o.box[1] < 25
            o.ignore = bool(o.cls < 0 or v[1] > 2 or too_small or p[0] > 70 or p[0] < 0)
            world.setdefault(o.track, {})[f] = ego[f].to_world(p[None, :2])[0]
        frames.setdefault(f, []).append(o)
    for f, objects in frames.items():
        for o in objects:
            if o.position is None:
                continue
            history = world[o.track]
            near = [g for g in range(f - 4, f + 5) if g in history]
            velocity = np.zeros(2)
            if len(near) >= 3:
                a = np.c_[np.ones(len(near)), (np.array(near) - f) * FRAME_TIME]
                velocity = np.linalg.lstsq(a, np.array([history[g] for g in near]), rcond=None)[0][1]
            state = ego[f]
            v = state.rotate_to_ego(velocity[None])
            o.risk = float(risk(o.position[None], v, state.speed, state.yaw_rate, np.array([max(o.cls, 0)]))[0])
    return frames


def load_scan(root: str | Path, sequence: int, frame: int) -> np.ndarray:
    path = Path(root, "velodyne", f"{sequence:04d}", f"{frame:06d}.bin")
    if not path.exists():  # a few frames are missing in the official archive
        return np.zeros((0, 4), np.float32)
    return np.fromfile(path, np.float32).reshape(-1, 4)


def load_image(root: str | Path, sequence: int, frame: int) -> np.ndarray:
    import cv2

    return cv2.imread(str(Path(root, "image_02", f"{sequence:04d}", f"{frame:06d}.png")))


def image_shape(sequence: int) -> tuple[int, int]:
    return (376, 1241) if 14 <= sequence < 18 else (375, 1242)


def crop_to_view(points: np.ndarray, projection: Projection, shape: tuple[int, int]) -> np.ndarray:
    """Points inside the detection range of the LiDAR detector and inside the image."""
    points = points[(points[:, 0] > 0) & (points[:, 0] < 69.12) & (np.abs(points[:, 1]) < 39.68)]
    uv, depth = projection.project(points[:, :3])
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < shape[0])
    return points[(depth > 0) & inside]


def download(root: str | Path, kind: str, threads: int = 5) -> None:
    """Fetch only the frames of the benchmark by HTTP range requests (``velodyne`` or ``image_2``)."""
    from remotezip import RemoteZip

    folder, suffix = {"velodyne": ("velodyne", "bin"), "image_2": ("image_02", "png")}[kind]
    todo: queue.Queue = queue.Queue()
    for s in range(len(SEQUENCE_LENGTHS)):
        for f in frames_of(s):
            name = f"{folder}/{s:04d}/{f:06d}.{suffix}"
            if not Path(root, name).exists():
                todo.put(name)

    def work():
        archive = RemoteZip(_ARCHIVE.format(kind))
        while True:
            try:
                name = todo.get_nowait()
            except queue.Empty:
                return
            data = None
            for _ in range(4):
                try:
                    data = archive.read(f"training/{name}")
                    break
                except KeyError:
                    break  # frame absent in the official archive
                except Exception:
                    archive = RemoteZip(_ARCHIVE.format(kind))
            if data is None:
                print("missing", name, flush=True)
                continue
            path = Path(root, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(path.suffix + ".part")
            part.write_bytes(data)
            os.replace(part, path)

    workers = [threading.Thread(target=work) for _ in range(threads)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()


__all__ = [
    "FRAME_STEP",
    "EgoMotion",
    "LabelledObject",
    "crop_to_view",
    "download",
    "image_shape",
    "load_image",
    "load_labels",
    "load_projection",
    "load_scan",
]
