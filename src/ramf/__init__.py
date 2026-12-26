"""RAMF: risk-aware multimodal fusion that learns from detection and from silence."""

from .calibration import CrossFitted, PlattScaling, group_folds
from .data import Candidates, Objects, logit, sigmoid
from .metrics import Evaluation, evaluate, paired_bootstrap
from .models import RAMF, FusionModel, FusionResult, available_models, create_model, register_model
from .risk import CollisionRisk, RiskRule

__version__ = "1.0.0"

__all__ = [
    "RAMF",
    "Candidates",
    "CollisionRisk",
    "CrossFitted",
    "Evaluation",
    "FusionModel",
    "FusionResult",
    "Objects",
    "PlattScaling",
    "RiskRule",
    "available_models",
    "create_model",
    "evaluate",
    "group_folds",
    "logit",
    "paired_bootstrap",
    "register_model",
    "sigmoid",
]
