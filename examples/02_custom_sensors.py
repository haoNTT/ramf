"""Fuse your own sensors: four modalities, one class, scores from any detector, NaN for silence."""

import numpy as np

from ramf import RAMF, Candidates

rng = np.random.default_rng(0)
n = 20_000
exists = rng.random(n) < 0.4
rain, darkness = rng.random(n), rng.random(n)


def detector(sensitivity, false_alarms):
    """Confidence of a simulated detector, NaN if it reports nothing."""
    reported = rng.random(n) < np.where(exists, sensitivity, false_alarms)
    score = np.clip(rng.normal(np.where(exists, 0.7, 0.4), 0.15), 0.01, 0.99)
    return np.where(reported, score, np.nan)


candidates = Candidates.from_scores(
    scores={
        "camera": detector(0.95 * (1 - 0.8 * darkness), 0.10),
        "thermal": detector(0.85 * (1 - 0.6 * rain), 0.15),
        "radar": detector(np.full(n, 0.75), 0.20),
        "v2x": detector(np.full(n, 0.40), 0.01),
    },
    # Descriptors of the sensing situation. They must exist for silent sensors as well.
    quality={
        "camera": np.stack([darkness, rain], 1),
        "thermal": rain[:, None],
        "radar": rain[:, None],
        "v2x": np.zeros((n, 0)),  # a modality without descriptors has a constant reliability per class
    },
    labels=exists.astype(float),
)

model = RAMF(epochs=30).fit(candidates)
result = model.predict(candidates)

# Why did the model decide this way? Silence of the camera counts against an object in daylight only.
silent = ~candidates.reports[:, 0]
for name, rows in (("bright", silent & (darkness < 0.2)), ("dark", silent & (darkness > 0.8))):
    print(
        f"camera silent, {name:6s}: credibility {result.silence[rows, 0].mean():.2f}, "
        f"contribution to the log-odds {result.contributions[rows, 0].mean():+.2f}, "
        f"object exists in {100 * exists[rows].mean():.0f} % of the cases"
    )

model.save("my_fusion.npz")  # plain arrays, no pickle
assert np.allclose(RAMF.load("my_fusion.npz").log_odds(candidates), result.log_odds)
print(f"saved a model with {model.n_parameters} parameters to my_fusion.npz")
