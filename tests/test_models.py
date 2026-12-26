import numpy as np
import pytest

from ramf import RAMF, Candidates, CrossFitted, available_models, create_model
from ramf.calibration import group_folds

LEARNED = ("concat_mlp", "cost_sensitive", "cross_modal_attention", "gating", "ramf")
RULES = ("dempster_shafer", "max_score", "proben", "score_averaging")


def test_registry():
    assert set(LEARNED) | set(RULES) <= set(available_models())
    with pytest.raises(KeyError, match="available"):
        create_model("does_not_exist")


@pytest.mark.parametrize("name", [*LEARNED, *RULES, "uncertainty_weighting"])
def test_models_rank_objects_above_clutter(name, train, test):
    options = {} if name in RULES else {"epochs": 12}
    if name == "uncertainty_weighting":
        options["clean_condition"] = "clear"
    z = create_model(name, **options).fit(train).log_odds(test)
    assert z.shape == (len(test),) and np.isfinite(z).all()
    assert np.mean(z[test.labels > 0]) > np.mean(z[test.labels == 0]) + 1


def test_training_is_deterministic(train, test):
    a, b = (RAMF(epochs=2, seed=3).fit(train).log_odds(test) for _ in range(2))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, RAMF(epochs=2, seed=4).fit(train).log_odds(test))


@pytest.fixture(scope="module")
def trained(train):
    return RAMF(epochs=25).fit(train)


def test_reliability_is_bounded_and_silence_never_supports(trained, test):
    r = trained.predict(test)
    assert ((r.reliability > 0) & (r.reliability < 1)).all()
    assert (r.evidence[~test.reports] < 0).all()
    used = np.where(test.reports, r.confirmation, r.silence)
    assert np.allclose(used, r.reliability)


def test_silence_of_a_failing_sensor_loses_credibility(trained, test):
    i = test.modalities.index("camera")
    silent = ~test.reports[:, i]
    health = test.quality["camera"][:, 1]
    credibility = trained.predict(test).silence[:, i]
    assert credibility[silent & (health > 0.9)].mean() > credibility[silent & (health < 0.3)].mean() + 0.05


def test_contributions_explain_the_log_odds(trained, test):
    r = trained.predict(test)
    prior = trained.net.prior.detach().numpy()[test.classes]
    assert np.allclose(r.contributions.sum(1) + prior, r.log_odds, atol=1e-4)


def test_fused_position_beats_the_worst_sensor(trained, test):
    ok = (test.labels > 0) & test.reports.all(1)
    error = np.linalg.norm(trained.predict(test).position - test.target_position, axis=1)[ok].mean()
    single = np.linalg.norm(test.positions[ok] - test.target_position[ok, None], axis=2).mean(0)
    assert error < single.max() and error < single.min() * 1.1


def test_save_and_load(trained, test, tmp_path):
    trained.save(tmp_path / "model.npz")
    again = RAMF.load(tmp_path / "model.npz")
    assert np.array_equal(trained.log_odds(test), again.log_odds(test))
    with pytest.raises(ValueError, match="modalities"):
        again.log_odds(test.drop_modality("map"))


def test_any_number_of_modalities_and_classes():
    rng = np.random.default_rng(0)
    for m, k in ((1, 1), (5, 3)):
        n = 600
        y = rng.random(n) < 0.5
        names = [f"s{i}" for i in range(m)]
        c = Candidates.from_scores(
            {s: np.where(rng.random(n) < 0.3 + 0.5 * y, 0.3 + 0.4 * y, np.nan) for s in names},
            {s: rng.random((n, i)) for i, s in enumerate(names)},
            classes=rng.integers(0, k, n),
            n_classes=k,
            labels=y.astype(float),
        )
        z = RAMF(epochs=30).fit(c).log_odds(c)
        assert z[y].mean() > z[~y].mean()


def test_cross_fitting_calibrates(train, test):
    model = CrossFitted(lambda: RAMF(epochs=25)).fit(train)
    p = model.predict_proba(test)
    assert abs(p.mean() - test.labels.mean()) < 0.03
    assert model.predict(test).reliability.shape == test.reports.shape


def test_folds_keep_groups_together():
    groups = np.repeat(np.arange(7), 10)
    for a, b in group_folds(groups, 3):
        assert not set(a) & set(b) and set(a) | set(b) == set(range(7))
    with pytest.raises(ValueError):
        group_folds(np.zeros(5), 2)
