"""Alternative matching rules and safety subsets that do not use the risk score."""

from __future__ import annotations

import numpy as np

from ...data import Candidates
from ...pipeline import VEHICLE, VRU
from ...schema import one_to_one_labels
from .raw import EgoMotion, load_labels
from .splits import FRAME_TIME

__all__ = ["MATCHING_RULES", "rematch", "safety_subsets"]

#: Names of the supported rules. ``standard`` is the rule stored in the candidate tables.
MATCHING_RULES = {
    "standard": "2 m / 1 m or 10 % of the range, or image overlap above 0.6",
    "distance": "2 m / 1 m",
    "half_distance": "1 m / 0.5 m",
    "overlap_3d": "3D IoU 0.7 / 0.5",
}
_TEMPLATES = {VEHICLE: (1.63, 3.88, 1.53), VRU: (0.65, 0.9, 1.74)}  # for candidates without LiDAR box


def iou_3d(a: np.ndarray, b: np.ndarray) -> float:
    """Overlap of two boxes ``x, y, z, w, l, h, yaw``."""
    import cv2

    rect = [((q[0], q[1]), (q[3], q[4]), -np.degrees(q[6])) for q in (a, b)]
    kind, region = cv2.rotatedRectangleIntersection(*rect)
    if kind == 0 or region is None:
        return 0.0
    height = max(0, min(a[2] + a[5], b[2] + b[5]) - max(a[2], b[2]))
    i = cv2.contourArea(cv2.convexHull(region)) * height
    return i / (np.prod(a[3:6]) + np.prod(b[3:6]) - i)


def rematch(data: Candidates, table: np.ndarray, columns, rule: str, root) -> Candidates:
    """Candidates with labels under another matching rule.

    ``table`` is the candidate table that ``data`` was made from. ``root`` holds the KITTI labels.
    """
    if rule == "standard":
        return data
    if rule not in MATCHING_RULES:
        raise ValueError(f"unknown rule {rule!r}; choose from {tuple(MATCHING_RULES)}")
    col = {c: i for i, c in enumerate(columns)}
    box = table[:, [col[f"lidar.{k}"] for k in ("z", "width", "length", "height", "yaw")]].astype(float)
    position = table[:, [col["x"], col["y"]]].astype(float)
    lidar = data.reports[:, data.modalities.index("lidar")]
    labels = {int(s): load_labels(root, int(s)) for s in np.unique(data.group)}

    n = len(data)
    match, distance, risk = -np.ones(n, np.int64), np.full(n, 1e3), np.zeros(n)
    ignore = data.ignore.copy()
    was_matched = data.instance >= 0
    order = np.lexsort((data.condition, data.frame, data.group))
    key = np.stack([data.group, data.frame], 1)[order]
    cuts = np.flatnonzero((np.diff(key, axis=0) != 0).any(1)) + 1
    for rows in np.split(order, cuts):
        s, f = int(data.group[rows[0]]), int(data.frame[rows[0]])
        objects = labels[s].get(f, [])
        for i in rows:
            cls, best, found = int(data.classes[i]), 1.0, -1
            for m, o in enumerate(objects):
                if o.position is None or not _eligible(o, cls):
                    continue
                d = np.hypot(*(position[i] - o.position))
                base = 2.0 if cls == VEHICLE else 1.0
                if rule == "overlap_3d" and not o.ignore:
                    if d > 5:
                        continue
                    shape = (*box[i],) if lidar[i] else (o.z, *_TEMPLATES[cls], np.pi / 2)
                    h, w, length = o.size
                    truth = np.array([*o.position, o.z, w, length, h, o.rotation])
                    d = (1 - iou_3d(np.array([*position[i], *shape]), truth)) / (0.3 if cls == VEHICLE else 0.5)
                elif o.ignore:
                    d /= max(base, 0.1 * np.hypot(*o.position))
                else:
                    d /= base * (0.5 if rule == "half_distance" else 1)
                if d < best:
                    best, found = d, m
            distance[i] = best
            if found >= 0:
                match[i], ignore[i], risk[i] = found, objects[found].ignore, objects[found].risk
            elif was_matched[i] and not data.ignore[i]:
                ignore[i] = False  # matched under the standard rule, now a false positive
    instance = np.where(match >= 0, (data.group.astype(np.int64) * 1100 + data.frame) * 200 + match, -1)
    return data.with_matching(instance, ignore, one_to_one_labels(data.condition, instance, ignore, distance), risk)


def _eligible(o, cls: int) -> bool:
    return o.cls == cls or (o.cls < 0 and (o.kind in ("Person", "Person_sitting")) == (cls == VRU))


def safety_subsets(data: Candidates, root) -> dict[str, np.ndarray]:
    """Boolean masks over ``data.objects``, derived from annotations only.

    ``ttc2`` and ``ttc3`` use the time to collision from the measured range rate. ``path`` contains
    objects within 2 m of the path that the ego vehicle drove in the following 4 s.
    """
    g = data.objects
    out = {k: np.zeros(len(g), bool) for k in ("ttc2", "ttc3", "path", "path_vru")}
    for s in np.unique(g.group):
        ego, distance = EgoMotion(root, int(s)), {}
        for f, objects in load_labels(root, int(s)).items():
            for o in objects:
                if o.position is not None:
                    distance.setdefault(o.track, {})[f] = np.hypot(*o.position)
        for i in np.flatnonzero(g.group == s):
            f, history = int(g.frame[i]), distance[int(g.track[i])]
            near = [k for k in range(f - 4, f + 5) if k in history]
            if len(near) >= 3:
                rate, now = np.polyfit((np.array(near) - f) * FRAME_TIME, [history[k] for k in near], 1)
                ttc = now / -rate if rate < -0.5 else 1e3
                out["ttc2"][i], out["ttc3"][i] = ttc < 2, ttc < 3
            h = np.arange(f, min(f + 41, len(ego)))
            p = np.stack([ego.x[h], ego.y[h]], 1)
            if len(p) < 2 or np.hypot(*(p[-1] - p[0])) <= 2:
                continue
            target, step = ego[f].to_world(g.position[i][None])[0], np.diff(p, axis=0)
            t = ((target - p[:-1]) * step).sum(1) / np.maximum((step**2).sum(1), 1e-9)
            gap = np.hypot(*(p[:-1] + np.clip(t, 0, 1)[:, None] * step - target).T).min()
            out["path"][i] = gap < 2.0
            out["path_vru"][i] = gap < 2.0 and g.classes[i] == VRU
    return out
