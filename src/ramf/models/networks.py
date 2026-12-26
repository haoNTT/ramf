"""Network baselines on flat candidate features."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..data import Candidates
from ..metrics import rank, threshold_at_fppf
from ._training import class_columns, run_epochs, single_threaded, standardize
from .base import FusionModel, register_model

__all__ = ["ConcatMLP", "CostSensitiveMLP", "GatingNetwork", "flat_features"]


def flat_features(data: Candidates, scores: bool = True) -> np.ndarray:
    """All information of a candidate in one row.

    A dataset can provide its own matrix through ``data.extras["network_input"]`` and, without
    detector scores and risk, ``data.extras["gate_input"]``.
    """
    key = "network_input" if scores else "gate_input"
    if key in data.extras:
        return np.asarray(data.extras[key], np.float32)
    parts = [data.reports, class_columns(data.classes, data.n_classes), data.context, data.agreement]
    if scores:
        parts += [data.log_odds, data.risk[:, None]]
    parts += [data.quality[m] for m in data.modalities] + [data.environment]
    return np.concatenate(parts, 1).astype(np.float32)


def _mlp(n_in: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))


class _Gate(nn.Module):
    def __init__(self, n_in, n_modalities, n_classes, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Linear(hidden, n_modalities))
        self.alpha = nn.Parameter(torch.full((n_modalities, n_classes), 0.8))
        self.beta = nn.Parameter(torch.zeros(n_modalities, n_classes))
        self.prior = nn.Parameter(torch.zeros(n_classes))

    def forward(self, x, log_odds, reports, c):
        w = torch.softmax(self.net(x) + (reports - 1) * 20, 1)
        calibrated = self.alpha[:, c].T * log_odds + self.beta[:, c].T
        return reports.shape[1] * (w * calibrated * reports).sum(1) + self.prior[c]


@register_model("gating")
class GatingNetwork(FusionModel):
    """Softmax weights over the calibrated scores of the reporting modalities."""

    def __init__(self, epochs: int = 14, hidden: int = 48, seed: int = 0):
        self.epochs, self.hidden, self.seed = epochs, hidden, seed

    def _inputs(self, data, stats=None):
        x, stats = standardize(flat_features(data, scores=False), stats)
        t = [torch.from_numpy(np.asarray(v, np.float32)) for v in (x, data.log_odds, data.reports)]
        return (*t, torch.from_numpy(data.classes)), stats

    @single_threaded
    def fit(self, data: Candidates) -> GatingNetwork:
        torch.manual_seed(self.seed)
        inputs, self.stats = self._inputs(data)
        self.net = net = _Gate(inputs[0].shape[1], len(data.modalities), data.n_classes, self.hidden)
        y = torch.from_numpy(np.asarray(data.labels, np.float32))
        run_epochs(
            net,
            np.flatnonzero(data.usable),
            lambda j, _: F.binary_cross_entropy_with_logits(net(*(v[j] for v in inputs)), y[j]),
            self.epochs,
            self.seed,
            clip=None,
        )
        return self

    @single_threaded
    @torch.no_grad()
    def log_odds(self, data: Candidates) -> np.ndarray:
        return self.net(*self._inputs(data, self.stats)[0]).numpy()


@register_model("concat_mlp")
class ConcatMLP(FusionModel):
    """Two hidden layers on the concatenation of all scores, descriptors and the risk value."""

    clip: float | None = None

    def __init__(self, epochs: int = 4, hidden: int = 48, seed: int = 0):
        self.epochs, self.hidden, self.seed = epochs, hidden, seed

    def _prepare(self, data: Candidates):
        x, self.stats = standardize(flat_features(data))
        torch.manual_seed(self.seed)
        self.net = _mlp(x.shape[1], self.hidden)
        return torch.from_numpy(x), torch.from_numpy(np.asarray(data.labels, np.float32))

    @single_threaded
    def fit(self, data: Candidates) -> ConcatMLP:
        x, y = self._prepare(data)
        run_epochs(
            self.net,
            np.flatnonzero(data.usable),
            lambda j, _: F.binary_cross_entropy_with_logits(self.net(x[j])[:, 0], y[j]),
            self.epochs,
            self.seed,
            clip=self.clip,
        )
        return self

    @single_threaded
    @torch.no_grad()
    def log_odds(self, data: Candidates) -> np.ndarray:
        x, _ = standardize(flat_features(data), self.stats)
        return self.net(torch.from_numpy(x))[:, 0].numpy()


@register_model("cost_sensitive")
class CostSensitiveMLP(ConcatMLP):
    """Concat-MLP with a cost-sensitive loss whose costs follow validation feedback.

    Object-level adaptation of the cost-sensitive objective of GT-CSAT (Ding et al., Appl. Sci. 16(8),
    3944, 2026). The adaptation keeps the asymmetric costs and their multiplicative update after each
    epoch. It adds the annotated risk to the miss cost, sets the sign of the false-alarm update for a
    false-positive budget, and omits the adversarial generator.

    Parameters
    ----------
    risk_gain
        Factor of the annotated risk in the miss cost.
    validation_groups
        Function that maps the training groups to the groups that drive the feedback. By default the
        last third of the groups.
    """

    clip = 1.0

    def __init__(
        self,
        epochs: int = 4,
        hidden: int = 48,
        risk_gain: float = 8.0,
        rate: float = 0.05,
        target_miss_rate: float = 0.10,
        fppf: float = 0.5,
        warmup: int = 3,
        validation_groups: Callable[[Sequence[int]], Sequence[int]] | None = None,
        seed: int = 0,
    ):
        super().__init__(epochs, hidden, seed)
        self.risk_gain, self.rate, self.target, self.fppf = risk_gain, rate, target_miss_rate, fppf
        self.warmup, self.validation_groups = warmup, validation_groups
        self.schedule: list[tuple[float, float]] = []

    @single_threaded
    def fit(self, data: Candidates) -> CostSensitiveMLP:
        """Learn the cost schedule on a split of the training groups, then replay it on all of them."""
        groups = sorted(data.frames)
        pick = self.validation_groups or (lambda g: g[-max(len(g) // 3, 1) :])
        held = set(pick(groups))
        self.schedule = self._train(
            data.select_groups([g for g in groups if g not in held]), data.select_groups(sorted(held)), None
        )
        self._train(data, None, self.schedule)
        return self

    def _train(self, data, validation, schedule):
        x, y = self._prepare(data)
        risk = torch.from_numpy(np.where(data.labels > 0, data.object_risk, 0).astype(np.float32))
        cost, history, threshold = [5.0, 1.0], [], [None]

        def loss(j, epoch):
            miss, false_alarm = schedule[epoch] if schedule else cost
            z, t = self.net(x[j])[:, 0], y[j]
            p = torch.sigmoid(z)
            penalty = t * miss * (1 + self.risk_gain * risk[j]) * (1 - p) + (1 - t) * false_alarm * p
            return F.binary_cross_entropy_with_logits(z, t) + (penalty / 5.0).mean()

        def feedback(epoch):
            if schedule:
                return
            history.append(tuple(cost))
            if epoch + 1 < self.warmup:
                return
            z = self.log_odds(validation)
            if epoch + 1 == self.warmup:
                threshold[0] = threshold_at_fppf(z, validation, self.fppf)
            miss_rate, fp = self._rates(z, validation, threshold[0])
            cost[0] = float(np.clip(cost[0] * np.exp(self.rate * (miss_rate - self.target)), 1, 20))
            cost[1] = float(np.clip(cost[1] * np.exp(self.rate * (fp / self.fppf - 1)), 1, 20))

        run_epochs(
            self.net, np.flatnonzero(data.usable), loss, self.epochs, self.seed, self.clip, on_epoch_end=feedback
        )
        return schedule or history

    @staticmethod
    def _rates(z, data, threshold):
        """High-risk miss rate and false positives per frame at a fixed threshold."""
        index, hit = rank(np.where(z >= threshold, z, -np.inf), data)
        found = data.object_id[index[hit]]
        risky = data.objects.risk >= 0.5
        fp = (~hit).sum() / (data.n_frames * len(data.conditions))
        return 1 - np.isin(data.objects.object_id[risky], found).mean(), fp
