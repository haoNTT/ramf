"""Common interface and registry of fusion models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np

from ..data import Candidates, sigmoid

__all__ = ["FusionModel", "available_models", "create_model", "register_model"]

_REGISTRY: dict[str, Callable[..., FusionModel]] = {}


class FusionModel(ABC):
    """A fusion model maps candidates to the log-odds that the object exists."""

    @abstractmethod
    def fit(self, data: Candidates) -> FusionModel:
        """Train on labelled candidates and return ``self``."""

    @abstractmethod
    def log_odds(self, data: Candidates) -> np.ndarray:
        """Existence log-odds, one value per candidate."""

    def predict_proba(self, data: Candidates) -> np.ndarray:
        """Existence probability. Calibrated only after :class:`ramf.CrossFitted` or Platt scaling."""
        return sigmoid(self.log_odds(data))


def register_model(name: str) -> Callable:
    """Class decorator that makes a model available to :func:`create_model` and to the CLI."""

    def wrap(factory):
        if name in _REGISTRY:
            raise KeyError(f"model {name!r} is already registered")
        _REGISTRY[name] = factory
        return factory

    return wrap


def create_model(name: str, **kwargs) -> FusionModel:
    """Instantiate a registered model by name."""
    if name not in _REGISTRY:
        raise KeyError(f"unknown model {name!r}; available: {', '.join(available_models())}")
    return _REGISTRY[name](**kwargs)


def available_models() -> tuple[str, ...]:
    """Names of all registered models."""
    return tuple(sorted(_REGISTRY))
