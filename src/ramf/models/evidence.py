"""RAMF: log-odds fusion with two-sided modality reliability.

Every modality contributes evidence whether or not it reports the candidate::

    l_m = alpha * x_m + beta     if modality m reports the candidate
    l_m = -delta                 if modality m is silent
    z   = sum_m r_m * l_m + gamma . agreement + b_class

The reliability ``r_m`` in (0, 1) is predicted from quality and environment descriptors, with separate
outputs for a report (*confirmation reliability*) and for silence (*silence credibility*).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..data import Candidates
from ._training import class_columns, run_epochs, single_threaded, standardize
from .base import FusionModel, register_model

__all__ = ["RAMF", "FusionResult"]


def _head(n_in: int, hidden: int, n_out: int) -> nn.Module:
    if n_in == 0:  # a modality without descriptors has a constant reliability
        return _Constant(n_out)
    return nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Linear(hidden, n_out))


class _Constant(nn.Module):
    def __init__(self, n_out: int):
        super().__init__()
        self.value = nn.Parameter(torch.zeros(n_out))

    def forward(self, x):
        return self.value.expand(len(x), -1)


@dataclass
class FusionResult:
    """Fusion output with all quantities needed to explain a decision. Arrays have ``n`` rows."""

    log_odds: np.ndarray
    reliability: np.ndarray  #: (n, M) weight used for each modality
    confirmation: np.ndarray  #: (n, M) reliability if the modality reported
    silence: np.ndarray  #: (n, M) credibility if the modality stayed silent
    evidence: np.ndarray  #: (n, M) unweighted evidence l_m
    position: np.ndarray | None = None  #: (n, 2) fused position
    modalities: tuple[str, ...] = ()

    @property
    def contributions(self) -> np.ndarray:
        """(n, M) weighted evidence. Its sum plus agreement and class prior gives the log-odds."""
        return self.reliability * self.evidence


class _EvidenceNet(nn.Module):
    def __init__(self, n_inputs, n_classes, n_agreement, hidden, silence, dynamic, bounded, state):
        super().__init__()
        self.silence, self.dynamic, self.bounded = silence, dynamic, bounded
        self.n_inputs = list(n_inputs)
        m = len(n_inputs)
        self.reliability = nn.ModuleList(_head(n, hidden, 2) for n in n_inputs)
        self.spread = nn.ModuleList(_head(n, hidden, 2) for n in n_inputs) if state else None
        self.alpha = nn.Parameter(torch.full((m, n_classes), 0.8))
        self.beta = nn.Parameter(torch.zeros(m, n_classes))
        self.delta = nn.Parameter(torch.full((m, n_classes), 2.0))
        self.prior = nn.Parameter(torch.zeros(n_classes))
        self.gamma = nn.Parameter(torch.zeros(max(n_agreement, 1), n_classes))

    def forward(self, q, reports, x, agreement, c):
        evidence, gates, both = [], [], []
        for i, head in enumerate(self.reliability):
            a, g = reports[:, i], head(q[i])
            counter = F.softplus(self.delta[i][c]) if self.silence else 0.0
            evidence.append(a * (self.alpha[i][c] * x[:, i] + self.beta[i][c]) - (1 - a) * counter)
            gates.append(torch.where(a > 0, g[:, 0], g[:, 1]))
            both.append(torch.sigmoid(g))
        evidence, gates = torch.stack(evidence, 1), torch.stack(gates, 1)
        if not self.dynamic:
            weight = torch.ones_like(gates)
        else:  # the unbounded variant linearizes the logistic function at zero
            weight = torch.sigmoid(gates) if self.bounded else 0.5 + gates / 4
        z = (weight * evidence).sum(1) + self.prior[c]
        for j in range(agreement.shape[1]):
            z = z + self.gamma[j][c] * agreement[:, j]
        spread = None if self.spread is None else torch.stack([h(v) for h, v in zip(self.spread, q)], 1)
        return z, weight, gates, evidence, spread, torch.stack(both, 1)


@register_model("ramf")
class RAMF(FusionModel):
    """Two-sided reliability fusion.

    Parameters
    ----------
    epochs, hidden, seed
        Training length, width of the reliability heads, and random seed.
    mu
        Weight of the reliability supervision. The target is the agreement of the evidence of a
        single modality with the label.
    nu
        Weight of the Gaussian likelihood that trains the state heads.
    silence
        If ``False``, silent modalities contribute no evidence.
    dynamic
        If ``False``, all modalities have the constant weight one.
    bounded
        If ``False``, the logistic function of the weights is replaced by its linearization.

    Notes
    -----
    Training uses labels only. Risk values never enter the objective, so the output can be calibrated
    as a probability and combined with any :class:`ramf.RiskRule` afterwards.
    """

    def __init__(
        self,
        epochs: int = 14,
        hidden: int = 24,
        mu: float = 0.3,
        nu: float = 0.1,
        silence: bool = True,
        dynamic: bool = True,
        bounded: bool = True,
        seed: int = 0,
    ):
        self.params = dict(
            epochs=epochs, hidden=hidden, mu=mu, nu=nu, silence=silence, dynamic=dynamic, bounded=bounded, seed=seed
        )
        self.net: _EvidenceNet | None = None
        self.stats: list = []
        self.modalities: tuple[str, ...] = ()

    def _inputs(self, data: Candidates, fit: bool = False):
        if not fit and data.modalities != self.modalities:
            raise ValueError(f"model was trained on modalities {self.modalities}, got {data.modalities}")
        q, stats = [], []
        onehot = class_columns(data.classes, data.n_classes)
        for i, m in enumerate(data.modalities):
            raw = np.concatenate([data.quality[m], data.environment], 1)
            z, s = standardize(raw, None if fit else self.stats[i])
            q.append(torch.from_numpy(np.concatenate([z, onehot], 1)))
            stats.append(s)
        if fit:
            self.stats, self.modalities = stats, data.modalities
        return (
            q,
            _tensor(data.reports),
            _tensor(data.log_odds),
            _tensor(data.agreement),
            torch.from_numpy(data.classes),
        )

    @staticmethod
    def _ray_frame(v: np.ndarray, angle: np.ndarray, inverse: bool = False) -> np.ndarray:
        """Rotate planar vectors into the frame (along ray, across ray) or back."""
        c, s = np.cos(angle), np.sin(angle)
        if v.ndim == 3:
            c, s = c[:, None], s[:, None]
        s = -s if inverse else s
        return np.stack([v[..., 0] * c + v[..., 1] * s, v[..., 1] * c - v[..., 0] * s], -1)

    @single_threaded
    def fit(self, data: Candidates) -> RAMF:
        p = self.params
        if data.labels is None:
            raise ValueError("training needs labels")
        state = data.positions is not None and data.target_position is not None
        torch.manual_seed(p["seed"])
        q, reports, x, agreement, c = self._inputs(data, fit=True)
        self.net = net = _EvidenceNet(
            [v.shape[1] for v in q],
            data.n_classes,
            agreement.shape[1],
            p["hidden"],
            p["silence"],
            p["dynamic"],
            p["bounded"],
            state,
        )
        y = _tensor(data.labels)
        if state:
            angle = np.zeros(len(data)) if data.ray_angle is None else data.ray_angle
            error = _tensor(self._ray_frame(data.positions - data.target_position[:, None], angle))

        def loss(j, _):
            t = y[j]
            z, _, gates, evidence, spread, _ = net([v[j] for v in q], reports[j], x[j], agreement[j], c[j])
            value = F.binary_cross_entropy_with_logits(z, t)
            target = 1 - (torch.sigmoid(evidence.detach()) - t[:, None]).abs()
            value = value + p["mu"] * F.binary_cross_entropy_with_logits(gates, target)
            if state:
                on, log_std = reports[j] * t[:, None], spread.clamp(-4, 3)
                nll = (log_std + 0.5 * (error[j].clamp(-10, 10) / torch.exp(log_std)) ** 2).sum(-1)
                value = value + p["nu"] * (nll * on).sum() / on.sum().clamp_min(1)
            return value

        run_epochs(net, np.flatnonzero(data.usable), loss, p["epochs"], p["seed"], clip=5)
        return self

    @single_threaded
    @torch.no_grad()
    def predict(self, data: Candidates) -> FusionResult:
        """Fuse candidates and return log-odds, reliabilities, evidence and the fused position."""
        if self.net is None:
            raise RuntimeError("call fit() or load() first")
        z, weight, _, evidence, spread, both = self.net(*self._inputs(data))
        position = None
        if spread is not None and data.positions is not None:
            angle = np.zeros(len(data)) if data.ray_angle is None else data.ray_angle
            local = _tensor(self._ray_frame(data.positions, angle))
            fused = fuse_positions(local, spread, weight, _tensor(data.reports))
            position = self._ray_frame(fused.numpy().astype(float), angle, inverse=True)
        return FusionResult(
            log_odds=z.numpy(),
            reliability=weight.numpy(),
            confirmation=both[:, :, 0].numpy(),
            silence=both[:, :, 1].numpy(),
            evidence=evidence.numpy(),
            position=position,
            modalities=self.modalities,
        )

    def log_odds(self, data: Candidates) -> np.ndarray:
        return self.predict(data).log_odds

    @property
    def n_parameters(self) -> int:
        return 0 if self.net is None else sum(p.numel() for p in self.net.parameters())

    def save(self, path: str | Path) -> None:
        """Store the model as a plain ``.npz`` archive without pickled objects."""
        if self.net is None:
            raise RuntimeError("nothing to save: the model is not trained")
        arrays = {f"net/{k}": v.numpy() for k, v in self.net.state_dict().items()}
        for i, (mean, std) in enumerate(self.stats):
            arrays[f"stats/{i}/mean"], arrays[f"stats/{i}/std"] = mean, std
        meta = dict(
            modalities=np.array(self.modalities),
            n_inputs=np.array(self.net.n_inputs),
            n_classes=self.net.alpha.shape[1],
            n_agreement=self.net.gamma.shape[0],
            state=self.net.spread is not None,
            **{f"param/{k}": v for k, v in self.params.items()},
        )
        np.savez_compressed(path, **arrays, **{f"meta/{k}": v for k, v in meta.items()})

    @classmethod
    def load(cls, path: str | Path) -> RAMF:
        """Load a model stored with :meth:`save`."""
        with np.load(path, allow_pickle=False) as z:
            model = cls(**{k.split("param/")[1]: z[k].item() for k in z.files if "param/" in k})
            p, n_in = model.params, z["meta/n_inputs"].tolist()
            model.modalities = tuple(z["meta/modalities"].tolist())
            model.net = _EvidenceNet(
                n_in,
                int(z["meta/n_classes"]),
                int(z["meta/n_agreement"]),
                p["hidden"],
                p["silence"],
                p["dynamic"],
                p["bounded"],
                bool(z["meta/state"]),
            )
            model.net.load_state_dict({k[4:]: torch.from_numpy(z[k]) for k in z.files if k.startswith("net/")})
            model.stats = [(z[f"stats/{i}/mean"], z[f"stats/{i}/std"]) for i in range(len(n_in))]
        model.net.eval()
        return model


def fuse_positions(local, log_std, weight, reports):
    """Covariance intersection of diagonal estimates; the mixture weights are the normalized reliabilities."""
    omega = weight[..., None] * reports[..., None]
    omega = omega / omega.sum(1, keepdim=True).clamp_min(1e-6)
    information = omega * torch.exp(-2 * log_std.clamp(-4, 3))
    return (information * local).sum(1) / information.sum(1).clamp_min(1e-9)


def _tensor(a) -> torch.Tensor:
    return torch.from_numpy(np.asarray(a, np.float32))
