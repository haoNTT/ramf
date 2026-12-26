"""Data containers shared by all fusion models.

The unit of fusion is a *candidate*: one object hypothesis that at least one modality has proposed.
:class:`Candidates` stores, for ``n`` candidates and ``M`` modalities, which modality reports the
candidate, with which score, and in which sensing situation. Nothing in this module depends on a
specific sensor, detector or dataset.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

__all__ = ["Candidates", "Objects", "logit", "sigmoid"]

#: Offset between conditions when condition-specific object identifiers are formed.
_CONDITION_STRIDE = 10**12


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Logistic function."""
    return 1.0 / (1.0 + np.exp(-np.asarray(x)))


def logit(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Log-odds of a detector score, clipped to ``[eps, 1 - eps]``."""
    q = np.clip(p, eps, 1 - eps)
    return np.log(q / (1 - q))


@dataclass
class Objects:
    """Ground-truth objects, one row per object, frame and condition.

    Objects without any candidate must be included. They count as misses.
    """

    instance: np.ndarray  #: identifier that is equal across conditions
    condition: np.ndarray  #: index into ``Candidates.conditions``
    classes: np.ndarray
    risk: np.ndarray  #: ground-truth risk in [0, 1]
    group: np.ndarray  #: recording the object belongs to, e.g. a drive
    frame: np.ndarray
    track: np.ndarray  #: identity of the physical object within its group
    position: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.instance)

    @property
    def object_id(self) -> np.ndarray:
        return self.condition.astype(np.int64) * _CONDITION_STRIDE + self.instance

    def select(self, mask: np.ndarray) -> Objects:
        return Objects(**{f.name: _take(getattr(self, f.name), mask) for f in dataclasses.fields(self)})


@dataclass
class Candidates:
    """Object candidates of several modalities.

    Parameters
    ----------
    modalities
        Names of the ``M`` modalities, in the column order of ``reports`` and ``log_odds``.
    reports
        Boolean ``(n, M)`` array. ``False`` means that the modality is *silent* for the candidate.
    log_odds
        ``(n, M)`` detection log-odds. The value of a silent modality is ignored; use zero.
    quality
        One ``(n, d_m)`` array of descriptors per modality. Descriptors have to exist for silent
        modalities as well, because they determine how credible the silence is.
    environment
        ``(n, E)`` descriptors shared by all modalities. ``E`` may be zero.
    classes, n_classes
        Integer class of each candidate and the number of classes.
    agreement
        ``(n, A)`` non-negative terms that reward geometric agreement between modalities, for
        example an image-plane overlap. ``A`` may be zero.
    risk
        Run-time risk of each candidate in ``[0, 1]``. Used by :class:`ramf.RiskRule` only.
    positions, ray_angle
        Optional ``(n, M, 2)`` position estimates for state fusion, and the bearing of the viewing ray.
    labels, ignore, instance, object_risk, target_position, objects, frames
        Supervision. Only needed for training and evaluation.
    condition, conditions, group, frame
        Bookkeeping: sensing condition, recording and frame of each candidate.
    """

    modalities: tuple[str, ...]
    reports: np.ndarray
    log_odds: np.ndarray
    quality: dict[str, np.ndarray]
    classes: np.ndarray
    n_classes: int = 2
    environment: np.ndarray | None = None
    agreement: np.ndarray | None = None
    #: modalities involved in each agreement column; needed by :meth:`drop_modality`
    agreement_modalities: tuple[tuple[str, ...], ...] = ()
    #: further geometry used by network baselines only
    context: np.ndarray | None = None
    risk: np.ndarray | None = None
    #: optional ``(n, d_m)`` masks of descriptors that are undefined for some candidates
    quality_valid: dict[str, np.ndarray] = field(default_factory=dict)
    #: columns of ``quality[m]`` that describe the whole scene instead of the candidate
    scene_columns: dict[str, tuple[int, ...]] = field(default_factory=dict)
    positions: np.ndarray | None = None
    ray_angle: np.ndarray | None = None
    labels: np.ndarray | None = None
    ignore: np.ndarray | None = None
    instance: np.ndarray | None = None
    object_risk: np.ndarray | None = None
    target_position: np.ndarray | None = None
    condition: np.ndarray | None = None
    conditions: tuple[str, ...] = ("default",)
    group: np.ndarray | None = None
    frame: np.ndarray | None = None
    objects: Objects | None = None
    #: number of evaluated frames per group
    frames: dict[int, int] = field(default_factory=dict)
    frame_step: int = 1
    #: free-form per-candidate arrays, e.g. custom input matrices for network baselines
    extras: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.modalities = tuple(self.modalities)
        self.reports = np.asarray(self.reports, bool)
        self.log_odds = np.asarray(self.log_odds, float)
        n = len(self.reports)
        self.classes = np.asarray(self.classes, np.int64)
        for name, width in (("environment", 0), ("agreement", 0), ("context", 0)):
            if getattr(self, name) is None:
                setattr(self, name, np.zeros((n, width)))
        if self.risk is None:
            self.risk = np.zeros(n)
        if self.ignore is None:
            self.ignore = np.zeros(n, bool)
        for name in ("condition", "group", "frame"):
            if getattr(self, name) is None:
                setattr(self, name, np.zeros(n, np.int64))
        self._validate()

    def _validate(self) -> None:
        n, m = len(self.reports), len(self.modalities)
        if self.reports.shape != (n, m) or self.log_odds.shape != (n, m):
            raise ValueError(f"reports and log_odds must have shape ({n}, {m}) for modalities {self.modalities}")
        if set(self.quality) != set(self.modalities):
            raise ValueError(f"quality needs one entry per modality {self.modalities}, got {tuple(self.quality)}")
        for name, q in self.quality.items():
            if q.ndim != 2 or len(q) != n:
                raise ValueError(f"quality[{name!r}] must be a 2D array with {n} rows, got shape {q.shape}")
        if n and (self.classes.min() < 0 or self.classes.max() >= self.n_classes):
            raise ValueError(f"classes must lie in [0, {self.n_classes})")
        if self.agreement_modalities and len(self.agreement_modalities) != self.agreement.shape[1]:
            raise ValueError("agreement_modalities needs one entry per agreement column")
        if n and (np.min(self.risk) < 0 or np.max(self.risk) > 1):
            raise ValueError("risk must lie in [0, 1]")

    def __len__(self) -> int:
        return len(self.reports)

    @property
    def n_frames(self) -> int:
        """Number of evaluated frames per condition."""
        return int(sum(self.frames.values()))

    @property
    def object_id(self) -> np.ndarray:
        """Condition-specific identifier of the matched object, -1 for unmatched candidates."""
        if self.instance is None:
            raise ValueError("object_id needs `instance`")
        return np.where(self.instance >= 0, self.condition.astype(np.int64) * _CONDITION_STRIDE + self.instance, -1)

    @property
    def usable(self) -> np.ndarray:
        """Candidates that take part in training and evaluation."""
        return ~np.asarray(self.ignore, bool)

    def select(self, mask: np.ndarray) -> Candidates:
        """Subset of candidates. The object table is left unchanged."""
        n, new = len(self), {}
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            if isinstance(v, np.ndarray) and len(v) == n:
                v = _take(v, mask)
            elif isinstance(v, dict) and f.name in ("quality", "quality_valid", "extras"):
                v = {k: _take(a, mask) for k, a in v.items()}
            new[f.name] = v
        return Candidates(**new)

    def select_groups(self, groups: Sequence[int]) -> Candidates:
        """Candidates, objects and frame counts of the given recordings."""
        groups = [int(g) for g in groups]
        c = self.select(np.isin(self.group, groups))
        if self.objects is not None:
            c.objects = self.objects.select(np.isin(self.objects.group, groups))
        c.frames = {g: k for g, k in self.frames.items() if g in groups}
        return c

    def select_conditions(self, names: Sequence[str]) -> Candidates:
        """Candidates and objects of the given sensing conditions, re-indexed in the given order."""
        old = [self.conditions.index(k) for k in names]
        lut = np.full(len(self.conditions), -1)
        lut[old] = np.arange(len(old))
        c = self.select(np.isin(self.condition, old))
        c.condition, c.conditions = lut[c.condition], tuple(names)
        if self.objects is not None:
            c.objects = self.objects.select(np.isin(self.objects.condition, old))
            c.objects.condition = lut[c.objects.condition]
        return c

    def drop_modality(self, name: str) -> Candidates:
        """Remove one modality and all agreement terms that involve it. No candidate is removed."""
        i = self.modalities.index(name)
        keep = [j for j in range(len(self.modalities)) if j != i]
        cols = [j for j, m in enumerate(self.agreement_modalities) if name not in m]
        if not self.agreement_modalities:
            cols = list(range(self.agreement.shape[1]))
        return dataclasses.replace(
            self,
            modalities=tuple(self.modalities[j] for j in keep),
            reports=self.reports[:, keep],
            log_odds=self.log_odds[:, keep],
            quality={k: v for k, v in self.quality.items() if k != name},
            quality_valid={k: v for k, v in self.quality_valid.items() if k != name},
            scene_columns={k: v for k, v in self.scene_columns.items() if k != name},
            agreement=self.agreement[:, cols],
            agreement_modalities=tuple(self.agreement_modalities[j] for j in cols),
            positions=None if self.positions is None else self.positions[:, keep],
        )

    def without_scene_descriptors(self) -> Candidates:
        """Keep candidate-level descriptors only: no scene-level quality columns and no environment."""
        quality = {m: np.delete(q, list(self.scene_columns.get(m, ())), axis=1) for m, q in self.quality.items()}
        valid = {m: np.delete(q, list(self.scene_columns.get(m, ())), axis=1) for m, q in self.quality_valid.items()}
        return dataclasses.replace(
            self, quality=quality, quality_valid=valid, scene_columns={}, environment=np.zeros((len(self), 0))
        )

    def with_matching(
        self, instance: np.ndarray, ignore: np.ndarray, labels: np.ndarray, object_risk: np.ndarray
    ) -> Candidates:
        """Same candidates under another candidate-to-object matching rule."""
        return dataclasses.replace(self, instance=instance, ignore=ignore, labels=labels, object_risk=object_risk)

    @staticmethod
    def concatenate(parts: Sequence[Candidates]) -> Candidates:
        """Stack candidate sets with identical modalities, classes and descriptors."""
        first, new = parts[0], {}
        if any(p.modalities != first.modalities or p.conditions != first.conditions for p in parts):
            raise ValueError("all parts need the same modalities and conditions")
        for f in dataclasses.fields(first):
            v = getattr(first, f.name)
            if f.name in ("quality", "quality_valid", "extras"):
                v = {k: np.concatenate([getattr(p, f.name)[k] for p in parts]) for k in v}
            elif f.name == "frames":
                v = {g: k for p in parts for g, k in p.frames.items()}
            elif f.name == "objects" and v is not None:
                v = Objects(
                    **{
                        g.name: None
                        if getattr(v, g.name) is None
                        else np.concatenate([getattr(p.objects, g.name) for p in parts])
                        for g in dataclasses.fields(v)
                    }
                )
            elif isinstance(v, np.ndarray):
                v = np.concatenate([getattr(p, f.name) for p in parts])
            new[f.name] = v
        return Candidates(**new)

    @classmethod
    def from_scores(
        cls,
        scores: Mapping[str, np.ndarray],
        quality: Mapping[str, np.ndarray],
        classes: np.ndarray | None = None,
        **kwargs,
    ) -> Candidates:
        """Build candidates from detector confidences, with ``nan`` marking silence.

        >>> import numpy as np
        >>> c = Candidates.from_scores(
        ...     {"radar": np.array([0.9, np.nan]), "camera": np.array([0.7, 0.4])},
        ...     quality={"radar": np.zeros((2, 1)), "camera": np.zeros((2, 1))},
        ... )
        >>> c.reports.tolist()
        [[True, True], [False, True]]
        """
        names = tuple(scores)
        s = np.stack([np.asarray(scores[m], float) for m in names], 1)
        reports = ~np.isnan(s)
        classes = np.zeros(len(s), np.int64) if classes is None else classes
        kwargs.setdefault("n_classes", int(np.max(classes)) + 1 if len(classes) else 1)
        return cls(
            modalities=names,
            reports=reports,
            log_odds=np.where(reports, logit(np.where(reports, s, 0.5)), 0.0),
            quality={m: np.asarray(quality[m], float) for m in names},
            classes=classes,
            **kwargs,
        )


def _take(a, mask):
    return None if a is None else a[mask]
