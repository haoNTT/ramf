import numpy as np
import pytest

from ramf import Candidates


def make(n=4, **kwargs):
    base = dict(
        modalities=("a", "b"),
        reports=np.ones((n, 2), bool),
        log_odds=np.zeros((n, 2)),
        quality={"a": np.zeros((n, 1)), "b": np.zeros((n, 2))},
        classes=np.zeros(n, int),
    )
    return Candidates(**{**base, **kwargs})


def test_shapes_are_validated():
    with pytest.raises(ValueError, match="reports and log_odds"):
        make(log_odds=np.zeros((4, 3)))
    with pytest.raises(ValueError, match="one entry per modality"):
        make(quality={"a": np.zeros((4, 1))})
    with pytest.raises(ValueError, match="classes"):
        make(classes=np.array([0, 1, 2, 0]))
    with pytest.raises(ValueError, match="risk"):
        make(risk=np.array([0, 0.5, 1.2, 0]))


def test_from_scores_marks_nan_as_silence():
    c = Candidates.from_scores(
        {"a": np.array([0.9, np.nan]), "b": np.array([0.5, 0.2])}, {"a": np.zeros((2, 0)), "b": np.zeros((2, 0))}
    )
    assert c.reports.tolist() == [[True, True], [False, True]]
    assert c.log_odds[1, 0] == 0 and c.log_odds[0, 1] == pytest.approx(0)


def test_group_and_condition_selection(train):
    part = train.select_groups([1, 3]).select_conditions(("camera", "clear"))
    assert set(part.group) == {1, 3} and set(part.objects.group) == {1, 3}
    assert part.conditions == ("camera", "clear") and part.n_frames == 120
    source = train.select(train.condition == train.conditions.index("camera"))
    assert (part.condition == 0).sum() == np.isin(source.group, (1, 3)).sum()


def test_drop_modality_removes_dependent_agreement():
    c = make(agreement=np.arange(12.0).reshape(4, 3), agreement_modalities=(("a", "b"), ("a",), ("b",)))
    d = c.drop_modality("b")
    assert d.modalities == ("a",) and d.agreement.tolist() == [[1.0], [4.0], [7.0], [10.0]]
    assert len(d) == len(c)


def test_concatenate_round_trip(train):
    parts = [train.select_groups([g]) for g in sorted(train.frames)]
    merged = Candidates.concatenate(parts)
    assert len(merged) == len(train) and merged.n_frames == train.n_frames
    assert len(merged.objects) == len(train.objects)
