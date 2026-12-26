"""Token-based network baselines: one feature vector per modality.

Both models are object-level adaptations of published mechanisms, see the class documentation.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from torch import nn

from ..data import Candidates
from ._training import run_epochs, single_threaded, standardize
from .base import FusionModel, register_model

__all__ = ["CrossModalAttention", "UncertaintyWeighting", "match_clean_reports"]


def _encoder(n_in: int, width: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_in, width), nn.ReLU(), nn.Linear(width, width))


class _Tokens:
    """Inputs per modality: report flag, score, descriptors, environment, class, descriptor validity."""

    def __init__(self, data: Candidates, order: Sequence[str], stats: dict | None = None):
        n = len(data)
        onehot = np.eye(data.n_classes, dtype=np.float32)[data.classes]
        self.columns = [data.modalities.index(m) for m in order]
        reports = data.reports[:, self.columns].astype(np.float32)
        scores = (data.log_odds[:, self.columns] * data.reports[:, self.columns]).astype(np.float32)
        self.stats, self.u = {}, []
        for i, m in enumerate(order):
            quality = data.quality[m]
            raw = np.concatenate([quality, data.environment], 1)
            q, self.stats[m] = standardize(raw, stats[m] if stats else None)
            available = np.ones(n, np.float32)
            if m in data.quality_valid:
                valid = data.quality_valid[m]
                q[:, : quality.shape[1]][~valid] = 0
                available = valid.all(1).astype(np.float32)
            token = [reports[:, i : i + 1], scores[:, i : i + 1] / 2, q, onehot, available[:, None]]
            self.u.append(torch.from_numpy(np.concatenate(token, 1).astype(np.float32)))
        e = data.environment.shape[1]
        self.environment = torch.from_numpy(q[:, q.shape[1] - e :].copy())
        self.geometry = torch.from_numpy(np.concatenate([data.agreement, data.context], 1).astype(np.float32))
        self.reports = torch.from_numpy(reports)

    @property
    def dims(self) -> list[int]:
        return [v.shape[1] for v in self.u]

    def __getitem__(self, j):
        return [v[j] for v in self.u], self.reports[j], self.geometry[j], self.environment[j]


class _TokenModel(FusionModel):
    def __init__(self, epochs, width, order, seed):
        self.epochs, self.width, self.order, self.seed = epochs, width, order, seed

    @single_threaded
    @torch.no_grad()
    def log_odds(self, data: Candidates) -> np.ndarray:
        return self.net(*_Tokens(data, self._order(data), self.stats)[slice(None)])["z"].numpy()

    def _order(self, data) -> tuple[str, ...]:
        return tuple(self.order or data.modalities)


class _WeightingNet(nn.Module):
    def __init__(self, dims, n_geometry, d):
        super().__init__()
        self.encoder = nn.ModuleList(_encoder(n, d) for n in dims)
        self.score, self.uncertainty, self.weight = (nn.ModuleList(nn.Linear(d, 1) for _ in dims) for _ in range(3))
        self.classifier = nn.Sequential(nn.Linear(d + len(dims) + n_geometry, d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, u, reports, geometry, environment):
        h = [f(v) for f, v in zip(self.encoder, u)]
        score = torch.cat([f(v) for f, v in zip(self.score, h)], 1)
        sigma = F.softplus(torch.cat([f(v) for f, v in zip(self.uncertainty, h)], 1)) + 1e-4
        gate = torch.cat([f(v) for f, v in zip(self.weight, h)], 1) - torch.log(sigma)
        w = torch.softmax(gate + (reports - 1) * 1e4, 1)
        fused = (w[..., None] * torch.stack(h, 1)).sum(1)
        z = self.classifier(torch.cat([fused, reports, geometry], 1))[:, 0]
        return dict(z=z, score=score, sigma=sigma, weight=w)


@register_model("uncertainty_weighting")
class UncertaintyWeighting(_TokenModel):
    """Softmax weights from learned heteroscedastic uncertainty.

    Object-level adaptation of AFW-Net (Zhang et al., Sensors 26(12), 3728, 2026). It keeps the weighting
    by learned uncertainty and the supervision by a teacher trained on clean data. Small encoders and
    a classifier replace the gated-imaging encoder and the detection head.

    ``clean_condition`` names the undegraded condition for the teacher. Without such a condition in the
    training data, the uncertainty is not supervised.
    """

    def __init__(
        self,
        epochs: int = 7,
        width: int = 24,
        uncertainty_weight: float = 0.5,
        auxiliary_weight: float = 0.1,
        clean_condition: str = "Clear",
        order: Sequence[str] | None = None,
        seed: int = 0,
    ):
        super().__init__(epochs, width, order, seed)
        self.lam_u, self.lam_a, self.clean = uncertainty_weight, auxiliary_weight, clean_condition

    @single_threaded
    def fit(self, data: Candidates) -> UncertaintyWeighting:
        order = self._order(data)
        tokens = _Tokens(data, order)
        self.stats = tokens.stats
        y = torch.from_numpy(np.asarray(data.labels, np.float32))
        index, n_geometry = np.flatnonzero(data.usable), tokens.geometry.shape[1]

        def supervised(o, j):
            a = tokens.reports[j]
            per_score = F.binary_cross_entropy_with_logits(
                o["score"], y[j][:, None].expand_as(o["score"]), reduction="none"
            )
            main = F.binary_cross_entropy_with_logits(o["z"], y[j])
            return main + self.lam_a * (per_score * a).sum() / a.sum()

        teach = self.clean in data.conditions and data.positions is not None
        if teach:
            torch.manual_seed(1000 + self.seed)
            teacher = _WeightingNet(tokens.dims, n_geometry, self.width)
            clean = index[data.condition[index] == data.conditions.index(self.clean)]
            run_epochs(
                teacher, clean, lambda j, _: supervised(teacher(*tokens[j]), j), self.epochs, 1000 + self.seed, 1.0
            )
            pairs = match_clean_reports(data, self.clean)[:, tokens.columns]
            with torch.no_grad():
                score = teacher(*tokens[slice(None)])["score"].numpy()
            paired = torch.from_numpy((pairs >= 0).astype(np.float32))
            target = torch.from_numpy(np.take_along_axis(score, np.maximum(pairs, 0), 0).astype(np.float32))

        torch.manual_seed(self.seed)
        self.net = net = _WeightingNet(tokens.dims, n_geometry, self.width)

        def loss(j, _):
            o = net(*tokens[j])
            value = supervised(o, j)
            if teach:
                s = o["sigma"]
                nll = ((o["score"] - target[j]) ** 2 / (2 * s**2) + torch.log(s)) * paired[j]
                value = value + self.lam_u * nll.sum() / paired[j].sum().clamp_min(1)
            return value

        run_epochs(net, index, loss, self.epochs, self.seed, clip=1.0)
        return self


class _AttentionNet(nn.Module):
    def __init__(self, dims, n_geometry, n_environment, d, heads):
        super().__init__()
        m = len(dims)
        self.encoder = nn.ModuleList(_encoder(n, d) for n in dims)
        self.modality = nn.Parameter(torch.randn(m, d) * 0.02)
        self.query, self.key, self.value, self.out = (nn.Linear(d, d) for _ in range(4))
        self.gate, self.norm, self.heads = nn.Linear(2 * d, d), nn.LayerNorm(d), heads
        self.classifier = nn.Sequential(nn.Linear(m * d + n_environment + n_geometry, 48), nn.ReLU(), nn.Linear(48, 1))
        self.register_buffer("mask", torch.eye(m) * -1e9)  # a token attends to the other modalities only

    def forward(self, u, reports, geometry, environment):
        h = torch.stack([f(v) for f, v in zip(self.encoder, u)], 1) + self.modality
        b, m, d = h.shape

        def split(x):
            return x.view(b, m, self.heads, d // self.heads).transpose(1, 2)

        scale = (d // self.heads) ** 0.5
        attention = split(self.query(h)) @ split(self.key(h)).transpose(2, 3) / scale + self.mask
        attention = torch.softmax(attention, -1)
        crossed = (attention @ split(self.value(h))).transpose(1, 2).reshape(b, m, d)
        crossed = self.norm(self.out(crossed))
        g = torch.sigmoid(self.gate(torch.cat([h, crossed], -1)))
        fused = (g * h + (1 - g) * crossed).flatten(1)
        z = self.classifier(torch.cat([fused, environment, geometry], 1))[:, 0]
        return dict(z=z, attention=attention)


@register_model("cross_modal_attention")
class CrossModalAttention(_TokenModel):
    """Attention between modality tokens with a sigmoid gate.

    Object-level adaptation of the bidirectional cross-modal attention of Xing and Wang (IEEE Open
    J. Comput. Soc. 6, 1463-1474, 2025). The gate is part of this implementation.
    """

    def __init__(
        self,
        epochs: int = 4,
        width: int = 24,
        heads: int = 3,
        attention_weight: float = 1e-3,
        order: Sequence[str] | None = None,
        seed: int = 0,
    ):
        super().__init__(epochs, width, order, seed)
        self.heads, self.lam = heads, attention_weight

    @single_threaded
    def fit(self, data: Candidates) -> CrossModalAttention:
        tokens = _Tokens(data, self._order(data))
        self.stats = tokens.stats
        y = torch.from_numpy(np.asarray(data.labels, np.float32))
        torch.manual_seed(self.seed)
        n_g, n_e, m = tokens.geometry.shape[1], tokens.environment.shape[1], len(tokens.u)
        self.net = net = _AttentionNet(tokens.dims, n_g, n_e, self.width, self.heads)

        def loss(j, _):
            o = net(*tokens[j])
            penalty = (o["attention"] ** 2).sum((2, 3)).mean() / m
            return F.binary_cross_entropy_with_logits(o["z"], y[j]) + self.lam * penalty

        run_epochs(net, np.flatnonzero(data.usable), loss, self.epochs, self.seed, clip=1.0)
        return self


def match_clean_reports(data: Candidates, clean: str = "Clear", radius: float = 1.0) -> np.ndarray:
    """Row of the undegraded counterpart of every report, or -1.

    Matched objects are paired by identity. Other reports are paired by mutual nearest neighbours of the
    same modality, class and frame within ``radius`` metres. The result has shape (n, M).
    """
    k0 = data.conditions.index(clean)
    key = data.group.astype(np.int64) * 1_000_000 + data.frame
    labelled = (data.instance >= 0) & (data.labels > 0)
    out = -np.ones((len(data), len(data.modalities)), np.int64)

    base = np.flatnonzero(data.condition == k0)
    lookup = {int(data.instance[i]): i for i in base if labelled[i]}
    same = np.array([lookup.get(int(o), -1) if ok else -1 for o, ok in zip(data.instance, labelled)])
    frames = np.unique(key, return_inverse=True)[1]
    for m in range(len(data.modalities)):
        xy = data.positions[:, m]
        points = np.stack([frames * 1000.0, data.classes * 500.0, xy[:, 0], xy[:, 1]], 1)
        on = data.reports[:, m]
        reference = base[on[base]]
        if not len(reference):
            continue
        tree = cKDTree(points[reference])
        for k in range(len(data.conditions)):
            rows = np.flatnonzero((data.condition == k) & on)
            if k == k0:
                out[rows, m] = rows
                continue
            if not len(rows):
                continue
            distance, nearest = tree.query(points[rows], distance_upper_bound=radius)
            ok = np.isfinite(distance)
            back = cKDTree(points[rows]).query(points[reference])[1]
            mutual = ok.copy()
            mutual[ok] = back[nearest[ok]] == np.flatnonzero(ok)
            mutual &= data.labels[rows] == 0
            out[rows[mutual], m] = reference[nearest[mutual]]
            partner = same[rows]
            paired = partner >= 0
            paired[paired] = on[partner[paired]]
            out[rows[paired], m] = partner[paired]
    return out
