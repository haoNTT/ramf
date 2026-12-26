"""Probability calibration without access to evaluation data."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from ._logistic import fit_logistic
from .data import Candidates
from .models.base import FusionModel

__all__ = ["CrossFitted", "PlattScaling", "group_folds"]


class PlattScaling:
    """Affine map ``A * z + B`` of log-odds with ``A > 0``, fitted by maximum likelihood."""

    def __init__(self, inverse_regularization: float = 1e4):
        self.c, self.slope, self.offset = inverse_regularization, 1.0, 0.0

    def fit(self, log_odds: np.ndarray, labels: np.ndarray) -> PlattScaling:
        ok = np.isfinite(log_odds)
        self.slope, self.offset = fit_logistic(np.asarray(log_odds)[ok], np.asarray(labels)[ok], self.c)
        if self.slope <= 0:
            raise ValueError("the scores are not positively related to the labels")
        return self

    def __call__(self, log_odds: np.ndarray) -> np.ndarray:
        return self.slope * log_odds + self.offset


def group_folds(groups: np.ndarray, k: int = 2, seed: int = 0) -> list[tuple[list[int], list[int]]]:
    """Split recordings into ``k`` folds. Frames of one recording never appear on both sides."""
    ids = np.unique(groups)
    if len(ids) < k:
        raise ValueError(f"{k} folds need at least {k} groups, got {len(ids)}")
    parts = np.array_split(np.random.default_rng(seed).permutation(ids), k)
    return [
        (sorted(int(g) for q, p in enumerate(parts) if q != i for g in p), sorted(int(g) for g in parts[i]))
        for i in range(k)
    ]


class CrossFitted(FusionModel):
    """Fusion model with cross-fitted Platt scaling.

    The calibration is estimated on out-of-fold predictions. The final model is then trained on all
    groups. The same procedure applies to rule-based and learned models, which keeps comparisons fair.

    >>> model = CrossFitted(lambda: RAMF(seed=0))          # doctest: +SKIP
    >>> p = model.fit(train).predict_proba(test)           # doctest: +SKIP
    """

    def __init__(
        self,
        factory: Callable[[], FusionModel],
        folds: int | Sequence[tuple[Sequence[int], Sequence[int]]] = 2,
    ):
        self.factory, self.folds = factory, folds
        self.model: FusionModel | None = None
        self.scaling = PlattScaling()

    @classmethod
    def from_parts(cls, model: FusionModel, slope: float, offset: float) -> CrossFitted:
        """Combine an already trained model with a known calibration."""
        out = cls(lambda: model)
        out.model, out.scaling.slope, out.scaling.offset = model, float(slope), float(offset)
        return out

    def fit(self, data: Candidates) -> CrossFitted:
        folds = group_folds(data.group, self.folds) if isinstance(self.folds, int) else self.folds
        scores, labels = [], []
        for train, held_out in folds:
            part = data.select_groups(held_out)
            z = self.factory().fit(data.select_groups(train)).log_odds(part)
            scores.append(z[part.usable])
            labels.append(part.labels[part.usable])
        self.scaling.fit(np.concatenate(scores), np.concatenate(labels))
        self.model = self.factory().fit(data)
        return self

    def log_odds(self, data: Candidates) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("call fit() first")
        return self.scaling(self.model.log_odds(data))

    def __getattr__(self, name):  # expose e.g. predict() of the wrapped model
        if name.startswith("_") or name in ("model", "factory", "folds", "scaling"):
            raise AttributeError(name)
        return getattr(self.__dict__.get("model"), name)
