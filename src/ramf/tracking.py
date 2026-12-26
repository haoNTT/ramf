"""Constant-velocity Kalman tracks with a recursive existence log-odds value."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["Track", "TrackingConfig"]


@dataclass(frozen=True)
class TrackingConfig:
    """Tracking parameters. Tuples hold one value per class (vehicle, vulnerable road user)."""

    acceleration_noise: tuple[float, ...] = (3.0, 1.2)
    initial_velocity_variance: tuple[float, ...] = (64.0, 4.0)
    default_size: tuple[tuple[float, float, float], ...] = ((1.6, 3.9, 1.5), (0.6, 0.8, 1.75))
    existence_decay: float = 0.85
    miss_penalty: float = 0.8
    birth_threshold: float = -0.8
    death_threshold: float = -3.0
    existence_range: tuple[float, float] = (-4.0, 7.0)
    max_missed: int = 4


@dataclass
class Track:
    """State ``x, y, vx, vy`` in a fixed world frame."""

    state: np.ndarray
    covariance: np.ndarray
    cls: int
    existence: float
    size: np.ndarray
    age: int = 1
    missed: int = 0
    innovation: float = 0.0
    identity: int = field(default=-1)

    @classmethod
    def start(cls, position, covariance, class_id, existence, size, config: TrackingConfig, identity=-1) -> Track:
        v = config.initial_velocity_variance[class_id]
        p = np.diag([0.0, 0.0, v, v])
        p[:2, :2] = covariance
        return cls(np.r_[position, 0, 0], p, class_id, existence, np.asarray(size), identity=identity)

    def predict(self, dt: float, config: TrackingConfig) -> None:
        f = np.eye(4)
        f[0, 2] = f[1, 3] = dt
        g = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        q = config.acceleration_noise[self.cls]
        self.state = f @ self.state
        self.covariance = f @ self.covariance @ f.T + g @ g.T * q * q
        self.existence *= config.existence_decay

    def update(self, measurement: np.ndarray, covariance: np.ndarray) -> None:
        s = self.covariance[:2, :2] + covariance
        gain = self.covariance[:, :2] @ np.linalg.inv(s)
        residual = measurement - self.state[:2]
        self.innovation = float(np.sqrt(residual @ np.linalg.solve(s, residual)))
        self.state = self.state + gain @ residual
        self.covariance = self.covariance - gain @ self.covariance[:2]

    @property
    def position_std(self) -> float:
        return float(np.sqrt(np.trace(self.covariance[:2, :2])))
