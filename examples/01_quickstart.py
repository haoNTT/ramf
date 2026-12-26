"""Train RAMF, calibrate it, apply the risk rule, and test it with an unfamiliar sensor failure.

Runs in about one minute on a laptop CPU. The data is synthetic.
"""

from ramf import RAMF, CrossFitted, RiskRule, evaluate
from ramf.datasets import make_synthetic

# Two radar/camera/map settings with sensor failures for training. The camera never fails here.
train = make_synthetic(conditions=("clear", "radar", "map"), seed=0)
known = make_synthetic(conditions=("clear", "radar", "map"), groups=4, seed=1)
unseen = make_synthetic(conditions=("camera",), groups=4, seed=2)

rule = RiskRule(lam=4.0)
variants = {
    "full model": dict(),
    "without silence evidence": dict(silence=False),
    "constant reliability": dict(dynamic=False),
}
print(f"{'':28s}{'known failures':>22s}{'unseen failure':>22s}")
print(f"{'':28s}{'HRMR      MR':>22s}{'HRMR      MR':>22s}")
for name, options in variants.items():
    # Two folds over the recordings calibrate the output, then the model is trained on all of them.
    model = CrossFitted(lambda options=options: RAMF(epochs=40, **options), folds=2).fit(train)
    cells = []
    for test in (known, unseen):
        z = model.log_odds(test)
        e = evaluate(rule.score(z, test.risk), test, probability=model.predict_proba(test))
        cells.append(f"{100 * e.mean('HRMR'):6.1f} % {100 * e.mean('MR'):6.1f} %")
    print(f"{name:28s}{cells[0]:>22s}{cells[1]:>22s}")
