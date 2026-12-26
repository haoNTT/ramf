"""KITTI tracking benchmark with six sensing conditions."""

from .loader import load_candidates
from .splits import CONDITIONS, EVALUATION_SEQUENCES, FOLDS, TRAINING_SEQUENCES

__all__ = ["CONDITIONS", "EVALUATION_SEQUENCES", "FOLDS", "TRAINING_SEQUENCES", "load_candidates"]
