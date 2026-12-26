"""One-dimensional logistic regression, independent of the scikit-learn version."""

from __future__ import annotations

import inspect

import numpy as np
from sklearn.linear_model import LogisticRegression

# scikit-learn 1.10 replaced the inverse regularization strength `C` by `alpha = 1 / C`.
_USES_ALPHA = "alpha" in inspect.signature(LogisticRegression).parameters


def fit_logistic(x: np.ndarray, labels: np.ndarray, inverse_regularization: float) -> tuple[float, float]:
    """Slope and intercept of the log-odds as a function of ``x``."""
    strength = {"alpha": 1 / inverse_regularization} if _USES_ALPHA else {"C": inverse_regularization}
    model = LogisticRegression(**strength).fit(np.asarray(x)[:, None], np.asarray(labels))
    return float(model.coef_[0, 0]), float(model.intercept_[0])
