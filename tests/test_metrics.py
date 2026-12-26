import numpy as np
import pytest

from ramf import evaluate, paired_bootstrap
from ramf.metrics import average_precision, expected_calibration_error, rank, threshold_at_fppf


def test_perfect_and_useless_scores(test):
    perfect = evaluate(test.labels.astype(float), test)
    in_set = np.isin(test.objects.object_id, test.object_id)
    assert perfect.mean("MR") == pytest.approx(1 - in_set.mean(), abs=0.01)
    noise = evaluate(np.random.default_rng(0).random(len(test)), test)
    assert noise.mean("mAP") < perfect.mean("mAP") - 0.2


def test_duplicates_are_false_positives(test):
    rows = np.flatnonzero(test.instance >= 0)[:3]
    double = test.select(np.r_[rows, rows])
    _, hit = rank(np.arange(6.0), double)
    assert hit.sum() == 3


def test_ignored_candidates_do_not_count(test):
    scores = np.random.default_rng(0).random(len(test))
    ignored = test.select(np.arange(len(test)))
    ignored.ignore = np.zeros(len(test), bool)
    ignored.ignore[:100] = True
    assert len(rank(scores, ignored)[0]) == len(test) - 100


def test_threshold_respects_the_budget(test):
    scores = np.random.default_rng(1).random(len(test))
    index, hit = rank(scores, test)
    t = threshold_at_fppf(scores, test, 0.5)
    assert (~hit[scores[index] >= t]).sum() <= 0.5 * test.n_frames * len(test.conditions)


def test_average_precision_by_hand():
    hit = np.array([1, 0, 1])
    precision = np.cumsum(hit) / np.arange(1, 4)
    assert average_precision(np.cumsum(hit) / 2, precision) == pytest.approx(0.5 * 1 + 0.5 * 2 / 3)


def test_calibration_error():
    y = np.array([0, 1] * 500)
    assert expected_calibration_error(np.full(1000, 0.5), y) == pytest.approx(0)
    assert expected_calibration_error(np.full(1000, 0.9), y) == pytest.approx(0.4)


def test_bootstrap_direction_and_coverage():
    units = np.repeat(np.arange(20), 50)
    rng = np.random.default_rng(0)
    a, b = rng.random(1000) < 0.8, rng.random(1000) < 0.6
    mean, low, high = paired_bootstrap(a, b, units)
    assert low < mean < high and low > 0
    assert paired_bootstrap(a, a, units) == (0.0, 0.0, 0.0)
