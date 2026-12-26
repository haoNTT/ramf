import numpy as np
import pytest

from ramf import CollisionRisk, RiskRule, logit

RISK = CollisionRisk()


def one(x, y=0.0, vx=0.0, vy=0.0, speed=12.0, yaw_rate=0.0, cls=0):
    return float(RISK(np.array([[x, y]]), np.array([[vx, vy]]), speed, yaw_rate, np.array([cls]))[0])


def test_rule_is_the_bayes_decision():
    rng = np.random.default_rng(0)
    p, risk, lam, cost = rng.uniform(0.01, 0.99, 500), rng.random(500), 3.0, 1.7
    expected = p * (1 + lam * risk) >= (1 - p) * cost
    assert np.array_equal(RiskRule(lam).decide(np.log(p / (1 - p)), risk, cost), expected)


def test_rule_is_monotone_and_neutral_without_risk():
    z = np.zeros(11)
    s = RiskRule(4.0).score(z, np.linspace(0, 1, 11))
    assert (np.diff(s) > 0).all() and s[0] == 0
    assert np.array_equal(RiskRule(0.0).score(z, np.ones(11)), z)
    with pytest.raises(ValueError):
        RiskRule(-1.0)


def test_collision_risk_behaviour():
    assert one(10) > one(30) > one(60)  # closer objects in the path
    assert one(15, y=0) > one(15, y=5)  # lateral distance
    assert one(20, cls=1) >= one(20, cls=0)  # vulnerable road users
    assert one(25, vx=12) < one(25, vx=0)  # same speed ahead
    assert one(20, speed=0.0) < 0.05  # standing ego vehicle
    curve = 12.0 * 0.05  # yaw rate for a curvature of 0.05 1/m
    assert one(20, y=10, yaw_rate=curve) > one(20, y=0, yaw_rate=curve)


def test_risk_stays_in_unit_interval():
    rng = np.random.default_rng(1)
    r = RISK(rng.uniform(-5, 70, (999, 2)), rng.normal(0, 10, (999, 2)), 15.0, 0.1, rng.integers(0, 2, 999))
    assert (r >= 0).all() and (r <= 1).all()


def test_logit_is_clipped():
    assert np.isfinite(logit(np.array([0.0, 1.0]))).all()
