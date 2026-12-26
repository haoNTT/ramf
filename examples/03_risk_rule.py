"""Add risk awareness to an existing detector without retraining it."""

import numpy as np

from ramf import CollisionRisk, RiskRule, logit

# Output of any calibrated detector: probability, position and velocity in ego axes, class.
names = ["parked car, far left", "car ahead, same speed", "pedestrian beside path", "pedestrian in path"]
probability = np.array([0.40, 0.40, 0.40, 0.40])
position = np.array([[25.0, 9.0], [35.0, 0.0], [22.0, 4.0], [22.0, 0.3]])
velocity = np.array([[0.0, 0.0], [13.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
classes = np.array([0, 0, 1, 1])  # 0: vehicle, 1: vulnerable road user

risk = CollisionRisk()(position, velocity, ego_speed=13.0, yaw_rate=0.0, classes=classes)
rule = RiskRule(lam=4.0)
accepted = rule.decide(logit(probability), risk, false_alarm_cost=1.0)

print(f"{'object':26s}{'probability':>12s}{'risk':>8s}{'score':>8s}   decision")
for row in zip(names, probability, risk, rule.score(logit(probability), risk), accepted):
    print(f"{row[0]:26s}{row[1]:12.2f}{row[2]:8.2f}{row[3]:+8.2f}   {'report' if row[4] else 'reject'}")
