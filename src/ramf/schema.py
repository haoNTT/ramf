"""Column layout of the reference camera, LiDAR and trajectory pipeline."""

from __future__ import annotations

import numpy as np

from .data import Candidates, Objects

__all__ = ["OBJECT_COLUMNS", "SENSOR_COLUMNS", "TABLE_COLUMNS", "table_to_candidates"]

_SCAN = tuple(f"scan.{i}" for i in range(5))
_IMAGE = tuple(f"image.{i}" for i in range(6))

#: Columns that the pipeline computes from sensor data.
SENSOR_COLUMNS = (
    *("lidar.reported", "lidar.log_odds", "camera.reported", "camera.log_odds", "track.reported", "track.log_odds"),
    *("class", "range", "bearing", "region.log_returns", "region.log_height", "region.truncated", "region.occlusion"),
    *("agreement.image_iou", "track.distance", "track.age", "track.missed", "track.innovation", "track.speed"),
    *_SCAN,
    *_IMAGE,
    *("scene.density", "ego.speed", "ego.yaw_rate", "risk"),
    *("lidar.x", "lidar.y", "camera.x", "camera.y", "track.x", "track.y", "track.position_std"),
    *("lidar.z", "lidar.width", "lidar.length", "lidar.height", "lidar.yaw", "x", "y"),
)
#: Columns that need ground truth.
LABEL_COLUMNS = (
    *("sequence", "frame", "object.index", "object.x", "object.y", "object.risk", "object.track"),
    *("ignore", "object.distance", "object.image_iou"),
)
TABLE_COLUMNS = SENSOR_COLUMNS + LABEL_COLUMNS
OBJECT_COLUMNS = ("sequence", "frame", "index", "class", "risk", "track", "x", "y")

_ENVIRONMENT = ("scene.density", "ego.speed", "ego.yaw_rate")
_QUALITY = {
    "lidar": ("range", "region.log_returns", "region.log_height", "region.occlusion", *_SCAN),
    "camera": ("range", "region.log_height", "region.truncated", "region.occlusion", *_IMAGE),
    "track": (
        *("range", "track.age", "track.missed", "track.innovation", "track.speed"),
        *("track.position_std", "track.distance"),
    ),
}
_SHARED = (  # descriptors of all modalities without repetition, in the order used by the reference models
    *("track.position_std", "track.age", "track.distance", "scene.density", *_IMAGE, *_SCAN, "region.log_height"),
    *("track.innovation", "track.missed", "region.log_returns", "region.occlusion", "ego.yaw_rate", "range"),
    *("track.speed", "region.truncated", "ego.speed"),
)
_FLAGS = ("lidar.reported", "camera.reported", "track.reported")
_SCORES = ("lidar.log_odds", "camera.log_odds", "track.log_odds")
_NETWORK = (
    *("lidar.reported", "lidar.log_odds", "camera.reported", "camera.log_odds", "track.reported", "track.log_odds"),
    *("class", "bearing", "agreement.image_iou", "risk", *_SHARED),
)
_MAX_FRAMES, _MAX_OBJECTS = 1100, 200  # bounds per sequence and frame, used to form identifiers


def table_to_candidates(
    table: np.ndarray,
    columns: tuple[str, ...],
    condition: np.ndarray | None = None,
    conditions: tuple[str, ...] = ("default",),
    objects: np.ndarray | None = None,
    object_condition: np.ndarray | None = None,
    frames: dict[int, int] | None = None,
    frame_step: int = 1,
) -> Candidates:
    """Convert a candidate table of the reference pipeline into :class:`ramf.Candidates`."""
    index = {name: i for i, name in enumerate(columns)}
    table = np.asarray(table, float)

    def col(name):
        return table[:, index[name]]

    def block(names):
        return table[:, [index[n] for n in names]]

    reports = block(_FLAGS) > 0
    seen = reports[:, 0] | reports[:, 1]
    lidar_valid = np.ones((len(table), len(_QUALITY["lidar"])), bool)
    lidar_valid[:, _QUALITY["lidar"].index("region.log_returns")] = seen
    kwargs = dict(
        modalities=("lidar", "camera", "track"),
        reports=reports,
        log_odds=block(_SCORES),
        quality={m: block(names).astype(np.float32) for m, names in _QUALITY.items()},
        quality_valid={
            "lidar": lidar_valid,
            "track": np.repeat(reports[:, 2:3], len(_QUALITY["track"]), 1),
        },
        scene_columns={"lidar": tuple(range(4, 9)), "camera": tuple(range(4, 10))},
        environment=block(_ENVIRONMENT).astype(np.float32),
        classes=col("class").astype(int),
        n_classes=2,
        agreement=np.stack([col("agreement.image_iou"), reports[:, 2] * np.exp(-col("track.distance"))], 1),
        agreement_modalities=(("lidar", "camera"), ("track",)),
        context=np.stack([col("bearing"), col("range") / 70], 1),
        risk=col("risk"),
        positions=block(("lidar.x", "lidar.y", "camera.x", "camera.y", "track.x", "track.y")).reshape(-1, 3, 2),
        ray_angle=np.arctan(col("bearing")),
        extras={
            "network_input": block(_NETWORK).astype(np.float32),
            "gate_input": block([n for n in _NETWORK if n not in (*_SCORES, "risk")]).astype(np.float32),
        },
        conditions=conditions,
        frame_step=frame_step,
        frames=frames or {},
    )
    if "object.index" not in index:
        return Candidates(**kwargs)

    condition = np.zeros(len(table), int) if condition is None else condition
    sequence, frame, obj = (col(n).astype(np.int64) for n in ("sequence", "frame", "object.index"))
    instance = np.where(obj >= 0, (sequence * _MAX_FRAMES + frame) * _MAX_OBJECTS + obj, -1)
    ignore = col("ignore") > 0
    truth = None
    if objects is not None:
        g = np.asarray(objects, float)
        s, f, i = (g[:, k].astype(np.int64) for k in range(3))
        truth = Objects(
            instance=(s * _MAX_FRAMES + f) * _MAX_OBJECTS + i,
            condition=np.zeros(len(g), int) if object_condition is None else object_condition,
            classes=g[:, 3].astype(int),
            risk=g[:, 4],
            group=s,
            frame=f,
            track=g[:, 5].astype(np.int64),
            position=g[:, 6:8],
        )
    return Candidates(
        **kwargs,
        condition=condition,
        group=sequence,
        frame=frame,
        instance=instance,
        ignore=ignore,
        labels=one_to_one_labels(condition, instance, ignore, col("object.distance")),
        object_risk=col("object.risk"),
        target_position=block(("object.x", "object.y")),
        objects=truth,
    )


def one_to_one_labels(condition, instance, ignore, distance) -> np.ndarray:
    """Label 1 for the closest usable candidate of each object, 0 for all others."""
    labels = np.zeros(len(instance))
    rows = np.flatnonzero((instance >= 0) & ~ignore)
    rows = rows[np.lexsort((distance[rows], instance[rows], condition[rows]))]
    if len(rows):
        new = np.r_[True, (np.diff(instance[rows]) != 0) | (np.diff(condition[rows]) != 0)]
        labels[rows[new]] = 1
    return labels
