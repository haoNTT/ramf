"""Regression against the reference results. Needs the candidate archive, see tests/conftest.py."""

import json
from pathlib import Path

import numpy as np
import pytest

from ramf import CrossFitted, RiskRule, evaluate
from ramf.benchmarks.kitti import METHODS
from ramf.datasets.kitti import EVALUATION_SEQUENCES, FOLDS, TRAINING_SEQUENCES, load_candidates
from ramf.pretrained import load_pretrained

REFERENCE = json.loads(Path(__file__).with_name("kitti_seed0.json").read_text())


@pytest.fixture(scope="module")
def splits(kitti_candidates):
    return (
        load_candidates(kitti_candidates, sequences=TRAINING_SEQUENCES),
        load_candidates(kitti_candidates, sequences=EVALUATION_SEQUENCES),
    )


def check(name, model, test):
    z = model.log_odds(test)
    e = evaluate(RiskRule(4.0).score(z, test.risk), test, model.predict_proba(test))
    for key, value in REFERENCE[name].items():
        assert e.mean(key) == pytest.approx(value, abs=1e-3), f"{name}/{key}"


def test_dataset_size(splits):
    train, test = splits
    assert len(train) == 235_930 and len(test) == 279_264 and test.n_frames == 1305


def test_pretrained_model(splits):
    check("RAMF", load_pretrained(), splits[1])


@pytest.mark.slow
@pytest.mark.parametrize("name", [n for n in METHODS if "only" not in n])
def test_method(name, splits):
    train, test = splits
    check(name, CrossFitted(METHODS[name].factory(0), FOLDS).fit(train), test)


def test_labels_are_one_to_one(splits):
    test = splits[1]
    ids = test.object_id[test.labels > 0]
    assert len(np.unique(ids)) == len(ids)
