"""Reference pipeline: camera, LiDAR and trajectory streams to fused objects, frame by frame.

:class:`CandidateBuilder` associates the detections of both sensors with predicted tracks and
attaches quality, environment and risk descriptors to every candidate. :class:`OnlineFusion`
combines it with a trained model and a :class:`ramf.RiskRule`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .data import Candidates, logit
from .geometry import Projection, image_ioa, image_iou, project_boxes
from .risk import CollisionRisk, RiskRule
from .schema import SENSOR_COLUMNS, table_to_candidates
from .tracking import Track, TrackingConfig

__all__ = [
    "CandidateBuilder",
    "CandidateFrame",
    "EgoState",
    "FrameInput",
    "FusedObject",
    "GroundPlaneLift",
    "OnlineFusion",
]

VEHICLE, VRU = 0, 1
_SENSOR_HEIGHT = -1.7  # ground level in the LiDAR frame


@dataclass
class EgoState:
    """Planar pose of the LiDAR in a fixed world frame, speed in m/s and yaw rate in rad/s."""

    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    speed: float = 0.0
    yaw_rate: float = 0.0

    def to_world(self, points):
        """Ego frame to world frame."""
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        x, y = points[:, 0], points[:, 1]
        return np.stack([c * x - s * y + self.x, s * x + c * y + self.y], 1)

    def rotate_to_ego(self, vectors):
        """World axes to ego axes, without translation."""
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        x, y = vectors[:, 0], vectors[:, 1]
        return np.stack([c * x + s * y, -s * x + c * y], 1)

    def to_ego(self, points):
        """World frame to ego frame."""
        return self.rotate_to_ego(points - [self.x, self.y])


@dataclass
class FrameInput:
    """Everything the pipeline needs for one frame."""

    #: (n, 9) ``score, x, y, z, w, l, h, yaw, class``
    lidar: np.ndarray
    #: (m, 6) ``x1, y1, x2, y2, score, class``
    camera: np.ndarray
    ego: EgoState
    projection: Projection
    image_shape: tuple[int, int]
    #: scan statistics, see :func:`ramf.descriptors.scan_statistics`
    scan: np.ndarray
    #: image statistics, see :func:`ramf.descriptors.image_statistics`
    image: np.ndarray
    #: number of LiDAR returns inside the region of each LiDAR and camera detection
    lidar_returns: np.ndarray
    camera_returns: np.ndarray


@dataclass
class CandidateFrame:
    """Candidates of one frame."""

    table: np.ndarray  #: one column per entry of ``ramf.schema.SENSOR_COLUMNS``
    boxes: np.ndarray  #: (n, 4) image region of each candidate
    from_camera: np.ndarray
    tracks: list[Track | None]

    def __len__(self) -> int:
        return len(self.table)

    def to_candidates(self) -> Candidates:
        return table_to_candidates(self.table, SENSOR_COLUMNS)


class GroundPlaneLift:
    """Forward distance of camera boxes by log-linear regression on height, ground contact and width."""

    def __init__(self, coefficients: np.ndarray, bottom: float = 370.0, border: tuple[float, float] = (5.0, 1230.0)):
        self.coefficients = np.asarray(coefficients, float)
        self.bottom, self.border = bottom, border

    def features(self, boxes, classes, projection: Projection) -> np.ndarray:
        f = projection.focal
        height = np.maximum(boxes[:, 3] - boxes[:, 1], 2)
        width = np.maximum(boxes[:, 2] - boxes[:, 0], 2)
        contact = np.maximum(boxes[:, 3] - projection.cy, 4)
        x = np.c_[
            np.ones(len(boxes)),
            np.log(f / height),
            np.log(f / contact),
            np.log(f / width),
            boxes[:, 3] > self.bottom,
            (boxes[:, 0] < self.border[0]) | (boxes[:, 2] > self.border[1]),
        ].astype(float)
        return np.c_[x * (classes == VEHICLE)[:, None], x * (classes == VRU)[:, None]]

    def fit(self, features, log_distance, iterations: int = 10, ridge: float = 1e-2) -> GroundPlaneLift:
        """Robust fit by iteratively re-weighted least squares."""
        penalty = ridge * np.eye(features.shape[1])
        w = np.linalg.solve(features.T @ features + penalty, features.T @ log_distance)
        for _ in range(iterations):
            weight = 1 / np.maximum(np.abs(features @ w - log_distance), 0.03)
            weighted = features * weight[:, None]
            w = np.linalg.solve(weighted.T @ features + penalty, weighted.T @ log_distance)
        self.coefficients = w
        return self

    def __call__(self, boxes, classes, projection: Projection) -> np.ndarray:
        """(n, 2) ground positions in the LiDAR frame."""
        if not len(boxes):
            return np.zeros((0, 2))
        z = np.exp(self.features(boxes, classes, projection) @ self.coefficients).clip(2, 75)
        u = (boxes[:, 0] + boxes[:, 2]) / 2
        points = np.c_[(u - projection.cx) * z / projection.focal, np.full(len(boxes), 1.0), z]
        return projection.to_lidar(points)[:, :2]


def camera_covariance(position: np.ndarray, yaw: float) -> np.ndarray:
    """Covariance of a lifted camera position. The range error dominates."""
    r = max(np.hypot(*position), 2)
    a = np.arctan2(position[1], position[0]) + yaw
    c, s = np.cos(a), np.sin(a)
    u = np.array([[c, -s], [s, c]])
    return u @ np.diag([(0.10 * r + 0.3) ** 2, (0.012 * r + 0.25) ** 2]) @ u.T


class CandidateBuilder:
    """Causal association of LiDAR, camera and trajectory streams.

    The builder is stateful. Call :meth:`reset` at the start of a recording and :meth:`step` once per
    frame. The trajectory evidence of a candidate is read before the current measurement updates the
    track, so it summarizes past observations only.
    """

    def __init__(
        self,
        lift: GroundPlaneLift,
        dt: float = 0.3,
        risk: CollisionRisk | None = None,
        tracking: TrackingConfig | None = None,
        max_range: float = 70.0,
    ):
        self.lift, self.dt, self.max_range = lift, dt, max_range
        self.risk = risk or CollisionRisk()
        self.config = tracking or TrackingConfig()
        self.reset()

    def reset(self) -> None:
        self.tracks: list[Track] = []
        self._next_identity = 0

    def step(self, frame: FrameInput) -> CandidateFrame:
        lidar, camera, ego = frame.lidar, frame.camera, frame.ego
        lidar_boxes = project_boxes(lidar[:, 1:8], frame.projection, frame.image_shape)
        overlap = image_iou(lidar_boxes, camera[:, :4])
        if overlap.size:
            overlap[lidar[:, 8][:, None] != camera[:, 5][None]] = 0
        lifted = self.lift(camera[:, :4], camera[:, 5], frame.projection)

        # sources of a candidate: (LiDAR index, camera index), -1 for silence
        pairs = self._pair(overlap, len(lidar), len(camera))
        position = np.array([lidar[i, 1:3] if i >= 0 else lifted[j] for i, j in pairs]).reshape(-1, 2)
        classes = np.array([lidar[i, 8] if i >= 0 else camera[j, 5] for i, j in pairs], int)

        for t in self.tracks:
            t.predict(self.dt, self.config)
        track_xy = ego.to_ego(np.array([t.state[:2] for t in self.tracks]).reshape(-1, 2))
        track_v = ego.rotate_to_ego(np.array([t.state[2:] for t in self.tracks]).reshape(-1, 2))
        assigned, distance = self._assign_tracks(pairs, position, classes, track_xy)
        n_measured = len(pairs)

        alone = self._unassigned_tracks(assigned, track_xy, frame)
        pairs = pairs + [(-1, -1)] * len(alone)
        assigned = np.r_[assigned, np.array(alone, int)].astype(int)
        distance = np.r_[distance, np.zeros(len(alone))]
        position = np.r_[position, track_xy[alone].reshape(-1, 2)]
        classes = np.r_[classes, np.array([self.tracks[j].cls for j in alone], int)].astype(int)

        table, regions = self._describe(
            frame, pairs, position, classes, assigned, distance, track_xy, track_v, lidar_boxes, lifted, overlap
        )
        tracks = [self.tracks[j] if j >= 0 else None for j in assigned]
        self._update_tracks(frame, pairs, position, classes, assigned, n_measured)
        return CandidateFrame(table, regions, np.array([j >= 0 for _, j in pairs], bool), tracks)

    @staticmethod
    def _pair(overlap, n_lidar, n_camera):
        matched = {}
        if overlap.size:
            rows, cols = linear_sum_assignment(-overlap)
            matched = {i: j for i, j in zip(rows, cols) if overlap[i, j] > 0.3}
        used = set(matched.values())
        return [(i, matched.get(i, -1)) for i in range(n_lidar)] + [(-1, j) for j in range(n_camera) if j not in used]

    def _assign_tracks(self, pairs, position, classes, track_xy):
        assigned, distance = -np.ones(len(pairs), int), np.zeros(len(pairs))
        if not pairs or not self.tracks:
            return assigned, distance
        blocked = 1e3
        cost = np.full((len(pairs), len(self.tracks)), blocked)
        track_class = np.array([t.cls for t in self.tracks])
        for a, (i, _) in enumerate(pairs):
            r = max(np.hypot(*position[a]), 1)
            ray = position[a] / r
            offset = track_xy - position[a]
            along, across = np.abs(offset @ ray), np.abs(offset @ np.array([-ray[1], ray[0]]))
            if i >= 0:
                c, limit = np.hypot(along, across) / (3.0 if classes[a] == VEHICLE else 1.5), 1.0
            else:  # camera-only candidates have a gate that is elongated along the viewing ray
                c, limit = np.hypot(along / (0.25 * r + 1.5), across / (0.03 * r + 0.8)) + 0.3, 1.3
            cost[a] = np.where((track_class == classes[a]) & (c < limit), c, blocked)
        for a, j in zip(*linear_sum_assignment(cost)):
            if cost[a, j] < 100:
                assigned[a], distance[a] = j, np.hypot(*(track_xy[j] - position[a]))
        return assigned, distance

    def _track_region(self, xy, size, frame):
        box = np.r_[xy, _SENSOR_HEIGHT, size, 0.0]
        return project_boxes(box[None], frame.projection, frame.image_shape)[0]

    def _unassigned_tracks(self, assigned, track_xy, frame):
        used, alone = set(assigned[assigned >= 0]), []
        for j, t in enumerate(self.tracks):
            if j in used or not 1 < track_xy[j, 0] < self.max_range:
                continue
            x1, y1, x2, y2 = self._track_region(track_xy[j], t.size, frame)
            if x2 - x1 >= 4 and y2 - y1 >= 4:
                alone.append(j)
        return alone

    def _describe(
        self, frame, pairs, position, classes, assigned, distance, track_xy, track_v, lidar_boxes, lifted, overlap
    ):
        n = len(pairs)
        if n == 0:
            return np.zeros((0, len(SENSOR_COLUMNS))), np.zeros((0, 4))
        lidar, camera, ego = frame.lidar, frame.camera, frame.ego
        tracks = [self.tracks[j] if j >= 0 else None for j in assigned]
        regions = np.array(
            [
                camera[j, :4]
                if j >= 0
                else lidar_boxes[i]
                if i >= 0
                else self._track_region(position[a], tracks[a].size, frame)
                for a, (i, j) in enumerate(pairs)
            ]
        )
        velocity = np.array(
            [track_v[assigned[a]] if t is not None and t.age >= 2 else [0, 0] for a, t in enumerate(tracks)]
        )
        risk = self.risk(position, velocity, ego.speed, ego.yaw_rate, classes)
        distance_ego = np.hypot(position[:, 0], position[:, 1])
        cover = image_ioa(regions, regions)
        np.fill_diagonal(cover, 0)
        cover[distance_ego[None] >= distance_ego[:, None]] = 0  # only nearer candidates occlude
        occlusion = cover.max(1)

        rows = []
        for a, (i, j) in enumerate(pairs):
            t, (x1, y1, x2, y2) = tracks[a], regions[a]
            returns = frame.lidar_returns[i] if i >= 0 else frame.camera_returns[j] if j >= 0 else -1
            row = {
                "lidar.reported": i >= 0,
                "lidar.log_odds": logit(lidar[i, 0]) if i >= 0 else 0,
                "camera.reported": j >= 0,
                "camera.log_odds": logit(camera[j, 4]) if j >= 0 else 0,
                "track.reported": t is not None,
                "track.log_odds": t.existence if t else 0,
                "class": classes[a],
                "range": distance_ego[a],
                "bearing": position[a, 1] / max(position[a, 0], 1),
                "region.log_returns": np.log1p(max(returns, 0)),
                "region.log_height": np.log(max(y2 - y1, 5)),
                "region.truncated": float(x1 < 3 or x2 > frame.image_shape[1] - 4),
                "region.occlusion": occlusion[a],
                "agreement.image_iou": overlap[i, j] if i >= 0 and j >= 0 else 0,
                "track.distance": distance[a],
                "track.age": min(t.age, 20) if t else 0,
                "track.missed": t.missed if t else 0,
                "track.innovation": t.innovation if t else 0,
                "track.speed": np.hypot(*velocity[a]),
                "scene.density": n,
                "ego.speed": ego.speed,
                "ego.yaw_rate": ego.yaw_rate,
                "risk": risk[a],
                "track.position_std": t.position_std if t else 0,
                "x": position[a, 0],
                "y": position[a, 1],
            }
            row |= {f"scan.{q}": v for q, v in enumerate(frame.scan)}
            row |= {f"image.{q}": v for q, v in enumerate(frame.image)}
            for name, xy in (
                ("lidar", lidar[i, 1:3] if i >= 0 else (0, 0)),
                ("camera", lifted[j] if j >= 0 else (0, 0)),
                ("track", track_xy[assigned[a]] if t else (0, 0)),
            ):
                row[f"{name}.x"], row[f"{name}.y"] = xy
            box = lidar[i, 3:8] if i >= 0 else [0] * 5
            row |= dict(zip(("lidar.z", "lidar.width", "lidar.length", "lidar.height", "lidar.yaw"), box))
            rows.append([row[c] for c in SENSOR_COLUMNS])
        return np.array(rows, float), regions

    def _update_tracks(self, frame, pairs, position, classes, assigned, n_measured):
        cfg, new = self.config, []
        for a, (i, j) in enumerate(pairs):
            if i < 0 and j < 0:
                continue
            evidence = max(
                logit(frame.lidar[i, 0]) + 0.5 if i >= 0 else -9, logit(frame.camera[j, 4]) + 0.3 if j >= 0 else -9
            )
            evidence = np.clip(evidence + (0.8 if i >= 0 and j >= 0 else 0), -1.5, 3)
            z = frame.ego.to_world(position[a : a + 1])[0]
            r = np.eye(2) * 0.09 if i >= 0 else camera_covariance(position[a], frame.ego.yaw)
            if assigned[a] >= 0:
                t = self.tracks[assigned[a]]
                t.update(z, r)
                t.existence = np.clip(t.existence + evidence, *cfg.existence_range)
                t.age, t.missed = t.age + 1, 0
            elif evidence > cfg.birth_threshold:
                size = frame.lidar[i, 4:7] if i >= 0 else cfg.default_size[classes[a]]
                new.append(Track.start(z, r, classes[a], evidence, size, cfg, self._next_identity))
                self._next_identity += 1
        hit = set(assigned[:n_measured][assigned[:n_measured] >= 0])
        for j, t in enumerate(self.tracks):
            if j not in hit:
                t.missed += 1
                t.existence -= cfg.miss_penalty
        self.tracks = [t for t in self.tracks if t.missed <= cfg.max_missed and t.existence > cfg.death_threshold] + new


@dataclass
class FusedObject:
    """One accepted object."""

    position: np.ndarray
    cls: int
    probability: float  #: calibrated existence probability, independent of risk
    risk: float
    score: float  #: risk-adjusted score used for the decision
    reliability: dict[str, float]
    reported_by: tuple[str, ...]
    track: int | None


class OnlineFusion:
    """Candidate builder, calibrated fusion model and risk rule for frame-by-frame operation."""

    def __init__(self, builder: CandidateBuilder, model, rule: RiskRule | None = None, threshold: float = 0.0):
        self.builder, self.model = builder, model
        self.rule, self.threshold = rule or RiskRule(), threshold

    def reset(self) -> None:
        self.builder.reset()

    def step(self, frame: FrameInput) -> list[FusedObject]:
        """Fuse one frame. Objects are sorted by their risk-adjusted score."""
        built = self.builder.step(frame)
        if not len(built):
            return []
        c = built.to_candidates()
        result = self.model.predict(c)
        z = self.model.log_odds(c)
        score = self.rule.score(z, c.risk)
        position = result.position if result.position is not None else built.table[:, -2:]
        return [
            FusedObject(
                position=position[a],
                cls=int(c.classes[a]),
                probability=float(1 / (1 + np.exp(-z[a]))),
                risk=float(c.risk[a]),
                score=float(score[a]),
                reliability=dict(zip(c.modalities, result.reliability[a].round(3).tolist())),
                reported_by=tuple(m for m, r in zip(c.modalities, c.reports[a]) if r),
                track=built.tracks[a].identity if built.tracks[a] else None,
            )
            for a in np.argsort(-score)
            if score[a] >= self.threshold
        ]
