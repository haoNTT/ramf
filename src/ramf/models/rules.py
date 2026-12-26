"""Rule-based late fusion on class-wise calibrated detector scores."""

from __future__ import annotations

import numpy as np

from .._logistic import fit_logistic
from ..data import Candidates, sigmoid
from .base import FusionModel, register_model

__all__ = ["DempsterShafer", "MaxScore", "ProbEn", "ScoreAveraging", "SingleModality"]


def _log_odds(p: np.ndarray) -> np.ndarray:
    return np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))


class _Rule(FusionModel):
    """Platt calibration per modality and class, followed by :meth:`combine`."""

    def fit(self, data: Candidates) -> _Rule:
        shape = (len(data.modalities), data.n_classes)
        self.slope, self.offset, self.prior = np.ones(shape), np.zeros(shape), np.zeros(data.n_classes)
        for c in range(data.n_classes):
            ok = data.usable & (data.classes == c)
            rate = data.labels[ok].mean()
            self.prior[c] = np.log(rate / (1 - rate))
            for m in range(len(data.modalities)):
                j = ok & data.reports[:, m]
                if len(np.unique(data.labels[j])) < 2:
                    continue
                self.slope[m, c], self.offset[m, c] = fit_logistic(data.log_odds[j, m], data.labels[j], 100)
        return self

    def log_odds(self, data: Candidates) -> np.ndarray:
        calibrated = self.slope[:, data.classes].T * data.log_odds + self.offset[:, data.classes].T
        return self.combine(calibrated, data.reports, self.prior[data.classes], data)

    def combine(self, x, reports, prior, data) -> np.ndarray:
        raise NotImplementedError


@register_model("score_averaging")
class ScoreAveraging(_Rule):
    """Mean probability over modalities. A silent modality counts as zero."""

    def combine(self, x, reports, prior, data):
        return _log_odds(np.where(reports, sigmoid(x), 0.0).mean(1))


@register_model("max_score")
class MaxScore(_Rule):
    """Highest calibrated probability, as in non-maximum suppression across detectors."""

    def combine(self, x, reports, prior, data):
        return _log_odds(np.where(reports, sigmoid(x), 0.0).max(1))


@register_model("proben")
class ProbEn(_Rule):
    """Probabilistic ensembling. Independent evidence is added, and silent modalities are skipped."""

    def combine(self, x, reports, prior, data):
        z = prior.copy()
        for m in range(x.shape[1]):
            z = z + np.where(reports[:, m], x[:, m] - prior, 0)
        return z


@register_model("dempster_shafer")
class DempsterShafer(_Rule):
    """Subjective-logic opinions combined with Dempster's rule."""

    def combine(self, x, reports, prior, data):
        belief, disbelief, vacuity = np.zeros(len(x)), np.zeros(len(x)), np.ones(len(x))
        for m in range(x.shape[1]):
            p = sigmoid(x[:, m])
            u = np.where(reports[:, m], 2 / (2 + 4 * np.abs(p - 0.5) * 5), 1.0)
            b, d = (1 - u) * p, (1 - u) * (1 - p)
            norm = 1 - belief * d - disbelief * b
            belief, disbelief, vacuity = (
                (belief * b + belief * u + vacuity * b) / norm,
                (disbelief * d + disbelief * u + vacuity * d) / norm,
                vacuity * u / norm,
            )
        return _log_odds(belief + vacuity * sigmoid(prior))


@register_model("single_modality")
class SingleModality(_Rule):
    """One modality alone. Candidates that it does not report receive ``-inf``."""

    def __init__(self, modality: str):
        self.modality = modality

    def combine(self, x, reports, prior, data):
        i = data.modalities.index(self.modality)
        return np.where(reports[:, i], x[:, i], -np.inf)
