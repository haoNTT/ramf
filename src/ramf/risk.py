"""Collision risk and risk-aware decisions.

Both parts are independent of the fusion model. :class:`RiskRule` accepts the log-odds of *any*
calibrated detector or fusion method.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["CollisionRisk", "RiskRule"]


@dataclass(frozen=True)
class RiskRule:
    r"""Cost-sensitive decision with a risk-dependent miss cost.

    Let a miss cost :math:`1 + \lambda\rho` and a false alarm cost :math:`K`. Reporting an object with
    existence probability ``p`` is optimal if :math:`p (1 + \lambda\rho) \ge (1 - p) K`. In log-odds:

    .. math:: s = \mathrm{logit}(p) + \log(1 + \lambda\rho) \ge \log K

    The probability itself stays unchanged. ``lam = 0`` gives the risk-neutral decision.
    """

    lam: float = 4.0

    def __post_init__(self):
        if self.lam < 0:
            raise ValueError("lam must be non-negative")

    def score(self, log_odds: np.ndarray, risk: np.ndarray) -> np.ndarray:
        """Risk-adjusted score ``s``. It is monotone in the log-odds and in the risk."""
        return np.asarray(log_odds) + np.log1p(self.lam * np.asarray(risk))

    def decide(self, log_odds: np.ndarray, risk: np.ndarray, false_alarm_cost: float = 1.0) -> np.ndarray:
        """Boolean decision for a given false-alarm cost ``K``."""
        return self.score(log_odds, risk) >= np.log(false_alarm_cost)


@dataclass(frozen=True)
class CollisionRisk:
    """Collision risk in [0, 1] from the state of an object relative to the ego vehicle.

    The risk is the product of the proximity to the predicted ego path and the longitudinal urgency.
    Urgency is the larger of a time-to-collision term and a braking-distance term that follows the
    RSS safe distance. The frame is x forward, y left, in metres and seconds.
    """

    ttc_midpoint: float = 4.0
    ttc_scale: float = 0.8
    lateral_scale: float = 1.0
    horizon: float = 3.0
    ego_half_width: float = 0.95
    ego_front: float = 3.0
    response_time: float = 0.8
    response_acceleration: float = 2.0
    ego_braking: float = 5.0
    object_braking: float = 8.0
    #: half width of the object per class
    half_width: tuple[float, ...] = (0.9, 0.35)
    #: vulnerability exponent per class
    severity: tuple[float, ...] = (1.0, 1.5)

    def __call__(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        ego_speed: float,
        yaw_rate: float,
        classes: np.ndarray,
    ) -> np.ndarray:
        """Risk of ``n`` objects.

        ``position`` and ``velocity`` have shape (n, 2). The velocity is the absolute velocity
        expressed in ego axes.
        """
        x, y = position[:, 0], position[:, 1]
        vx, vy = velocity[:, 0], velocity[:, 1]
        v = max(float(ego_speed), 0.0)
        curvature = yaw_rate / v if v > 2 else 0.0

        gap = np.maximum(x - self.ego_front, 0.1)
        closing = v - vx
        ttc = np.where(closing > 0.3, gap / np.maximum(closing, 0.3), 99.0)

        now = y - 0.5 * curvature * x**2
        then = now + (vy - curvature * x * vx) * np.minimum(ttc, self.horizon)
        offset = np.where(now * then < 0, 0.0, np.minimum(np.abs(now), np.abs(then)))
        margin = offset - (self.ego_half_width + np.asarray(self.half_width)[classes])
        proximity = np.exp(-(np.maximum(margin, 0) ** 2) / (2 * self.lateral_scale**2))

        urgency = 1 / (1 + np.exp((ttc - self.ttc_midpoint) / self.ttc_scale))
        if v > 0.5:
            t, a = self.response_time, self.response_acceleration
            safe = v * t + 0.5 * a * t**2 + (v + t * a) ** 2 / (2 * self.ego_braking)
            safe = np.maximum(safe - np.maximum(vx, 0) ** 2 / (2 * self.object_braking), 0)
            braking = 1 / (1 + np.exp((gap - safe) / np.maximum(0.15 * safe, 1.0)))
            urgency = np.maximum(urgency, braking)
        return 1 - (1 - proximity * urgency) ** np.asarray(self.severity)[classes]
