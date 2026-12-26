"""Register your own fusion model and compare it under the same calibration and metrics."""

import numpy as np

from ramf import FusionModel, register_model
from ramf.benchmarks.synthetic import compare_models


@register_model("majority_vote")
class MajorityVote(FusionModel):
    """Counts how many sensors report the candidate."""

    def fit(self, data):
        votes, y = data.reports.sum(1), data.labels
        self.table = np.array([y[votes == k].mean() if (votes == k).any() else 0.5 for k in range(9)])
        return self

    def log_odds(self, data):
        p = np.clip(self.table[data.reports.sum(1)], 1e-3, 1 - 1e-3)
        return np.log(p / (1 - p)) + 1e-3 * data.log_odds.sum(1)  # the score breaks ties


if __name__ == "__main__":
    print(compare_models(models=("majority_vote", "proben", "ramf"), held_out="camera"))
