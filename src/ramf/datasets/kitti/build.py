"""Build candidate tables from raw data and stored detections.

Three steps: run both detectors on degraded data (:func:`detect_camera`, :func:`detect_lidar`), then
associate the detections with tracks and labels (:func:`build_condition`).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from ... import degradation as deg
from ...descriptors import image_statistics, returns_in_regions, scan_statistics
from ...geometry import image_ioa, image_iou, project_boxes
from ...pipeline import VEHICLE, VRU, CandidateBuilder, FrameInput, GroundPlaneLift
from ...schema import LABEL_COLUMNS, SENSOR_COLUMNS
from .loader import save_candidates
from .raw import (
    EgoMotion,
    crop_to_view,
    image_shape,
    load_image,
    load_labels,
    load_projection,
    load_scan,
)
from .splits import CONDITIONS, FRAME_STEP, FRAME_TIME, SEQUENCE_LENGTHS, TRAINING_SEQUENCES, frames_of

_COCO = {0: VRU, 2: VEHICLE, 5: VEHICLE, 7: VEHICLE}
SEQUENCES = tuple(range(len(SEQUENCE_LENGTHS)))


def degrade_scan(points: np.ndarray, kind: str, sequence: int, frame: int) -> np.ndarray:
    """Deterministic LiDAR degradation of one frame."""
    if kind == "clean" or not len(points):
        return points
    level = deg.smooth_level(frame, sequence)
    rng = np.random.default_rng(sequence * 10007 + frame)
    if kind == "fog":
        return deg.lidar_fog(points, level, rng)
    return deg.beam_loss(points, level, rng, pattern_seed=77 + sequence)


def degrade_image(image: np.ndarray, kind: str, sequence: int, frame: int, depth=None) -> np.ndarray:
    """Deterministic image degradation of one frame."""
    level = deg.smooth_level(frame, sequence)
    if kind == "fog":
        return deg.image_fog(image, depth, level)
    if kind == "night":
        return deg.image_night(image, level, np.random.default_rng(sequence * 10007 + frame))
    if kind == "blur":
        return deg.image_motion_blur(image, level)
    return image


def detect_camera(root, store, kind: str, detector) -> None:
    """Run a camera detector on all frames. Rows: sequence, frame, x1, y1, x2, y2, score, COCO class."""
    import cv2

    rows, statistics, last = [], [], None
    for s in SEQUENCES:
        projection = load_projection(root, s)
        for f in frames_of(s):
            image, depth = load_image(root, s, f), None
            if kind == "fog":
                points = crop_to_view(load_scan(root, s, f), projection, image.shape)
                if len(points) > 1000:  # reuse the previous depth map if the scan is missing
                    last = deg.dense_depth(*projection.project(points[:, :3]), image.shape)
                depth = cv2.resize(last, (image.shape[1], image.shape[0]))
            image = degrade_image(image, kind, s, f, depth)
            found = detector(image)
            statistics.append([s, f, *image_statistics(image), *image.shape[:2]])
            rows += [[s, f, *r] for r in found]
        print(f"camera {kind}: sequence {s} done", flush=True)
    Path(store).mkdir(parents=True, exist_ok=True)
    np.save(Path(store, f"camera_{kind}.npy"), np.array(rows, np.float32))
    np.save(Path(store, f"camera_statistics_{kind}.npy"), np.array(statistics, np.float32))


def detect_lidar(root, store, kind: str, detector) -> None:
    """Run a LiDAR detector. Rows: sequence, frame, class, score, x, y, z, w, l, h, yaw."""
    rows = []
    for s in SEQUENCES:
        projection = load_projection(root, s)
        for f in frames_of(s):
            points = degrade_scan(load_scan(root, s, f), kind, s, f)
            rows += [[s, f, *r] for r in detector(crop_to_view(points, projection, image_shape(s)))]
        print(f"lidar {kind}: sequence {s} done", flush=True)
    Path(store).mkdir(parents=True, exist_ok=True)
    np.save(Path(store, f"lidar_{kind}.npy"), np.array(rows, np.float32))


def _by_frame(rows: np.ndarray) -> dict[tuple[int, int], np.ndarray]:
    key = rows[:, 0].astype(int) * 10_000 + rows[:, 1].astype(int)
    names, start = np.unique(key, return_index=True)
    return {divmod(int(k), 10_000): r[:, 2:].astype(float) for k, r in zip(names, np.split(rows, start[1:]))}


def _suppress(score, classes, duplicate) -> list[int]:
    """Greedy suppression in score order. ``duplicate`` is a boolean matrix of redundant pairs."""
    redundant = duplicate & (classes[:, None] == classes[None])
    keep: list[int] = []
    for i in np.argsort(-score):
        if not redundant[i, keep].any():
            keep.append(i)
    return keep


def load_camera_detections(store, kind: str) -> dict:
    """Boxes ``x1, y1, x2, y2, score, class`` per frame, with duplicates across merged classes removed."""
    rows = np.load(Path(store, f"camera_{kind}.npy"))
    out = {}
    for k, r in _by_frame(rows[np.isin(rows[:, 7], list(_COCO))]).items():
        c = np.array([_COCO[int(x)] for x in r[:, 5]])
        keep = _suppress(r[:, 4], c, image_iou(r[:, :4], r[:, :4]) >= 0.65)
        out[k] = np.c_[r[keep, :5], c[keep]]
    return out


def load_lidar_detections(store, kind: str) -> dict:
    """Boxes ``score, x, y, z, w, l, h, yaw, class`` per frame, with duplicates removed."""
    out = {}
    for k, r in _by_frame(np.load(Path(store, f"lidar_{kind}.npy"))).items():
        c = np.where(r[:, 0] == 2, VEHICLE, VRU)
        distance = np.hypot(*(r[:, None, 2:4] - r[None, :, 2:4]).transpose(2, 0, 1))
        keep = _suppress(r[:, 1], c, distance <= np.where(c == VRU, 0.6, 1.8)[:, None])
        out[k] = np.c_[r[keep, 1:], c[keep]]
    return out


def fit_lift(root, camera: dict) -> GroundPlaneLift:
    """Fit the camera lifting on undegraded training sequences."""
    lift, x, y = GroundPlaneLift(np.zeros(12)), [], []
    for s in TRAINING_SEQUENCES:
        projection, labels = load_projection(root, s), load_labels(root, s)
        for f in frames_of(s):
            boxes = camera.get((s, f))
            objects = [o for o in labels.get(f, []) if o.cls >= 0 and o.position is not None and o.occlusion < 2]
            if boxes is None or not objects:
                continue
            boxes = boxes[boxes[:, 4] > 0.3]
            if not len(boxes):
                continue
            overlap = image_iou(boxes[:, :4], np.array([o.box for o in objects]))
            best = overlap.argmax(1)
            ok = (overlap.max(1) > 0.7) & (np.array([objects[k].cls for k in best]) == boxes[:, 5])
            if ok.any():
                x.append(lift.features(boxes[ok, :4], boxes[ok, 5], projection))
                y += [np.log(max(objects[k].position[0], 1)) for k in best[ok]]
    return lift.fit(np.concatenate(x), np.array(y))


def match_labels(frame, objects, sequence: int, index: int) -> np.ndarray:
    """Ground-truth columns of all candidates of one frame.

    A candidate is eligible for an object of its class within 2 m (vehicle) or 1 m (vulnerable road
    user), or 10 % of the range if that is larger. Camera boxes with an overlap above 0.6 also qualify.
    """
    x, y = SENSOR_COLUMNS.index("x"), SENSOR_COLUMNS.index("y")
    rows, regions = [], [o.box for o in objects if o.kind == "DontCare"]
    for a, row in enumerate(frame.table):
        cls, box, position = int(row[SENSOR_COLUMNS.index("class")]), frame.boxes[a : a + 1], row[[x, y]]
        best, match = 1.0, -1
        for m, o in enumerate(objects):
            if o.position is None or not _same_kind(o, cls):
                continue
            tolerance = max(2.0 if cls == VEHICLE else 1.0, 0.1 * np.hypot(*o.position))
            d = np.hypot(*(o.position - position)) / tolerance
            if frame.from_camera[a] and image_iou(box, o.box[None])[0, 0] > 0.6:
                d = min(d, 0.5)
            if d < best:
                best, match = d, m
        ignore = box[0, 3] - box[0, 1] < 25
        if match >= 0:
            ignore = objects[match].ignore
        elif regions and image_ioa(box, np.array(regions)).max() > 0.5:
            ignore = True
        overlap = 0.0
        if frame.from_camera[a] and objects:
            overlap = image_iou(box, np.array([o.box for o in objects])).max()
        o = objects[match] if match >= 0 else None
        truth = (*o.position, o.risk, o.track) if o else (0, 0, 0, -1)
        rows.append([sequence, index, match, *truth, ignore, best, overlap])
    return np.array(rows, float).reshape(-1, len(LABEL_COLUMNS))


def _same_kind(o, cls: int) -> bool:
    if o.cls == cls:
        return True
    return o.cls < 0 and (o.kind in ("Person", "Person_sitting")) == (cls == VRU)


def build_condition(root, store, out, condition: str, lift: GroundPlaneLift, sequences=SEQUENCES) -> Path:
    """Associate all streams for one sensing condition and store the candidate table."""
    kind_c, kind_l = CONDITIONS[condition]
    camera, lidar = load_camera_detections(store, kind_c), load_lidar_detections(store, kind_l)
    statistics = {(int(r[0]), int(r[1])): r[2:] for r in np.load(Path(store, f"camera_statistics_{kind_c}.npy"))}
    tables, truths = [], []
    for s in sequences:
        projection, ego = load_projection(root, s), EgoMotion(root, s)
        labels = _labels(str(root), s)
        builder = CandidateBuilder(lift, dt=FRAME_STEP * FRAME_TIME)
        for f in frames_of(s):
            boxes_l, boxes_c = lidar.get((s, f), np.zeros((0, 9))), camera.get((s, f), np.zeros((0, 6)))
            points = crop_to_view(degrade_scan(load_scan(root, s, f), kind_l, s, f), projection, image_shape(s))
            uv, depth = projection.project(points[:, :3]) if len(points) else (np.zeros((0, 2)), np.zeros(0))
            image = statistics[s, f]
            frame = builder.step(
                FrameInput(
                    lidar=boxes_l,
                    camera=boxes_c,
                    ego=ego[f],
                    projection=projection,
                    image_shape=(int(image[6]), int(image[7])),
                    scan=scan_statistics(points),
                    image=image[:6],
                    lidar_returns=returns_in_regions(
                        uv, depth, project_boxes(boxes_l[:, 1:8], projection, image_shape(s)), 0.1
                    ),
                    camera_returns=returns_in_regions(uv, depth, boxes_c[:, :4]),
                )
            )
            objects = labels.get(f, [])
            if len(frame):
                tables.append(np.c_[frame.table, match_labels(frame, objects, s, f)])
            truths += [[s, f, m, o.cls, o.risk, o.track, *o.position] for m, o in enumerate(objects) if not o.ignore]
    return save_candidates(
        out, condition, np.concatenate(tables), SENSOR_COLUMNS + LABEL_COLUMNS, np.array(truths, float)
    )


@lru_cache(maxsize=32)
def _labels(root: str, sequence: int):
    return load_labels(root, sequence)
