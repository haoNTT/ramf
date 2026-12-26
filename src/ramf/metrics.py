"""Evaluation of object existence prediction.

All rates are measured at a fixed number of false positives per frame (FPPF), so methods with
different score scales can be compared without tuning thresholds.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from .data import Candidates, Objects

__all__ = [
    "Evaluation",
    "average_precision",
    "evaluate",
    "expected_calibration_error",
    "paired_bootstrap",
    "rank",
    "switch_rate",
    "threshold_at_fppf",
]


def rank(scores: np.ndarray, data: Candidates, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Candidates in descending score order and a flag for true positives.

    The first candidate of an object is a true positive. Further candidates of the same object are
    false positives. Ignored candidates and non-finite scores are left out.
    """
    ok = data.usable & np.isfinite(scores)
    index = np.flatnonzero(ok if mask is None else ok & mask)
    index = index[np.argsort(-scores[index], kind="stable")]
    ids = data.object_id[index]
    hit = np.zeros(len(index), bool)
    matched = np.flatnonzero(ids >= 0)
    hit[matched[np.unique(ids[matched], return_index=True)[1]]] = True
    return index, hit


def average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    """Area under the interpolated precision-recall curve."""
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    steps = np.diff(np.r_[0, recall])
    return float((steps * envelope).sum())


def expected_calibration_error(probability: np.ndarray, labels: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error with equal-width bins."""
    b = np.minimum((probability * bins).astype(int), bins - 1)
    return float(
        sum(
            abs(probability[b == i].mean() - labels[b == i].mean()) * (b == i).mean()
            for i in range(bins)
            if (b == i).any()
        )
    )


def threshold_at_fppf(scores: np.ndarray, data: Candidates, fppf: float = 0.5) -> float:
    """Smallest score threshold that respects the false-positive budget over all conditions."""
    index, hit = rank(scores, data)
    n = _budget(hit, fppf * data.n_frames * len(data.conditions))
    return float(scores[index[max(n - 1, 0)]])


def _budget(hit: np.ndarray, allowed: float) -> int:
    return int(np.searchsorted(np.cumsum(~hit), allowed, side="right"))


@dataclass
class Evaluation:
    """Metrics per condition, and the objects detected at the operating point."""

    conditions: tuple[str, ...]
    metrics: dict[str, list[float]] = field(default_factory=dict)
    detected: np.ndarray | None = None  #: one flag per row of the object table

    def mean(self, name: str) -> float:
        return float(np.mean(self.metrics[name]))

    def summary(self, percent: bool = True) -> dict[str, float]:
        """Means over conditions."""
        k = 100 if percent else 1
        return {m: round(k * self.mean(m), 2 if percent else 4) for m in self.metrics}


def evaluate(
    scores: np.ndarray,
    data: Candidates,
    probability: np.ndarray | None = None,
    fppf: float = 0.5,
    high_risk: float = 0.5,
    subsets: Mapping[str, np.ndarray] | None = None,
) -> Evaluation:
    """Evaluate scores per sensing condition.

    Returns
    -------
    Evaluation
        ``mAP`` over classes, risk-weighted ``rAP``, overall miss rate ``MR``, high-risk miss rate
        ``HRMR``, switch rate ``SR``, and with ``probability`` also ``ECE`` and ``Brier``.
        ``subsets`` maps names to boolean masks over the object table and adds ``MR/<name>``.
    """
    g = data.objects
    if g is None or not data.frames:
        raise ValueError("evaluation needs `objects` and `frames`")
    risky = g.risk >= high_risk
    detected = np.zeros(len(g), bool)
    ids = g.object_id
    out: dict[str, list[float]] = {}

    def add(name, value):
        out.setdefault(name, []).append(float(value))

    for k in range(len(data.conditions)):
        here, objects = data.condition == k, g.condition == k
        ap, rap = [], []
        for c in range(data.n_classes):
            index, hit = rank(scores, data, here & (data.classes == c))
            truth = objects & (g.classes == c)
            if not truth.any():
                continue
            precision = np.cumsum(hit) / np.arange(1, len(hit) + 1)
            ap.append(average_precision(np.cumsum(hit) / truth.sum(), precision))
            weight = g.risk[truth].sum()
            if data.object_risk is not None and weight > 0:
                rap.append(average_precision(np.cumsum(hit * data.object_risk[index]) / weight, precision))
            add(f"AP/{c}", ap[-1])
        add("mAP", np.mean(ap))
        add("rAP", np.mean(rap) if rap else np.nan)

        index, hit = rank(scores, data, here)
        n = _budget(hit, fppf * data.n_frames)
        found = np.isin(ids, data.object_id[index[:n][hit[:n]]]) & objects
        detected |= found
        add("MR", 1 - found[objects].mean())
        add("HRMR", 1 - found[objects & risky].mean() if (objects & risky).any() else np.nan)
        add("SR", switch_rate(found, g, objects, data.frame_step))
        for name, m in (subsets or {}).items():
            add(f"MR/{name}", 1 - found[objects & m].mean() if (objects & m).any() else np.nan)
        if probability is not None:
            ok = here & data.usable & np.isfinite(probability)
            p, y = probability[ok], data.labels[ok]
            add("ECE", expected_calibration_error(p, y))
            add("Brier", np.mean((p - y) ** 2))
    return Evaluation(data.conditions, out, detected)


def switch_rate(detected: np.ndarray, objects: Objects, mask: np.ndarray, frame_step: int = 1) -> float:
    """Share of consecutive frame pairs in which the detection state of an object flips."""
    rows = np.flatnonzero(mask)
    state = {(int(objects.group[i]), int(objects.track[i]), int(objects.frame[i])): bool(detected[i]) for i in rows}
    flips = [a != state[g, t, f + frame_step] for (g, t, f), a in state.items() if (g, t, f + frame_step) in state]
    return float(np.mean(flips)) if flips else float("nan")


def paired_bootstrap(
    detected_a: np.ndarray,
    detected_b: np.ndarray,
    units: np.ndarray,
    mask: np.ndarray | None = None,
    samples: int = 4000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float, float]:
    """Difference in detection rate ``a - b`` with a paired bootstrap interval.

    ``detected_a`` and ``detected_b`` hold one value per object, either flags or averages over seeds.
    Whole ``units`` such as drives are resampled, because objects within one drive are dependent.
    """
    mask = np.ones(len(units), bool) if mask is None else mask
    names, inverse = np.unique(units, return_inverse=True)
    n = len(names)
    rng = np.random.default_rng(seed)
    weight = np.array([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(samples)], float)
    difference = (np.asarray(detected_a, float) - np.asarray(detected_b, float)) * mask
    per_unit = np.bincount(inverse, difference, n)
    count = np.bincount(inverse, mask.astype(float), n)
    draws = (weight @ per_unit) / np.maximum(weight @ count, 1)
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(draws, [tail, 100 - tail])
    return float(difference.sum() / mask.sum()), float(low), float(high)
