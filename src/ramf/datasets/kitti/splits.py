"""Sequences, frames, folds and sensing conditions of the benchmark."""

from __future__ import annotations

TRAINING_SEQUENCES = (0, 2, 3, 4, 5, 7, 9, 11, 17, 20)
EVALUATION_SEQUENCES = (1, 6, 8, 10, 12, 13, 14, 15, 16, 18, 19)
#: Evaluation sequences from drives that the public PointPillars checkpoint has never seen.
DETECTOR_UNSEEN_SEQUENCES = (1, 8, 15, 19)
SEQUENCE_LENGTHS = (
    *(154, 447, 233, 144, 314, 297, 270, 800, 390, 803, 294),
    *(373, 78, 340, 106, 376, 209, 145, 339, 1059, 837),
)
FRAME_STEP = 3  # 10 Hz recordings evaluated at 3.3 Hz
FRAME_TIME = 0.1

_A, _B = (0, 3, 5, 9, 17), (2, 4, 7, 11, 20)
#: Two folds over the training sequences as (train, held-out) pairs.
FOLDS = ((_A, _B), (_B, _A))

#: Condition name -> (camera degradation, LiDAR degradation)
CONDITIONS = {
    "Clear": ("clean", "clean"),
    "Fog": ("fog", "fog"),
    "Night": ("night", "clean"),
    "Blur": ("blur", "clean"),
    "Beam": ("clean", "beam"),
    "Night+Beam": ("night", "beam"),
}
#: Held-out condition -> conditions removed from training
HELD_OUT = {
    "Fog": ("Fog",),
    "Night": ("Night", "Night+Beam"),
    "Blur": ("Blur",),
    "Beam": ("Beam", "Night+Beam"),
}


def frames_of(sequence: int) -> range:
    """Evaluated frame indices of one sequence."""
    return range(0, SEQUENCE_LENGTHS[sequence], FRAME_STEP)


def cost_feedback_sequences(sequences) -> list[int]:
    """Training sequences that drive the cost feedback of the cost-sensitive baseline."""
    s = set(sequences)
    if len(s) > 5:
        return [0, 9, 11]
    return [0, 17] if 9 in s else [2, 20]
