"""KITTI benchmark: train all methods, store scores, and report every table of the paper.

The work is split into two stages. :func:`run` trains models and stores calibrated log-odds.
:func:`report` evaluates stored scores and never trains anything.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..calibration import CrossFitted
from ..data import Candidates, sigmoid
from ..datasets.kitti.loader import candidate_file, load_candidates
from ..datasets.kitti.splits import (
    CONDITIONS,
    DETECTOR_UNSEEN_SEQUENCES,
    EVALUATION_SEQUENCES,
    FOLDS,
    HELD_OUT,
    TRAINING_SEQUENCES,
    cost_feedback_sequences,
)
from ..metrics import evaluate, paired_bootstrap
from ..models import create_model
from ..risk import RiskRule

__all__ = ["ABLATIONS", "METHODS", "Method", "report", "run"]

RULE = RiskRule(lam=4.0)
_TOKEN_ORDER = ("camera", "lidar", "track")


@dataclass(frozen=True)
class Method:
    """One row of a results table."""

    model: str
    options: dict = field(default_factory=dict)
    learned: bool = True
    prepare: Callable[[Candidates], Candidates] = lambda c: c

    def factory(self, seed: int):
        options = {**self.options, "seed": seed} if self.learned else self.options
        return lambda: create_model(self.model, **options)


#: Epochs and settings were selected by two-fold cross-validation on the training sequences.
METHODS: dict[str, Method] = {
    "LiDAR only": Method("single_modality", {"modality": "lidar"}, learned=False),
    "Camera only": Method("single_modality", {"modality": "camera"}, learned=False),
    "Evidential (DS)": Method("dempster_shafer", learned=False),
    "ProbEn": Method("proben", learned=False),
    "Score averaging": Method("score_averaging", learned=False),
    "Gating network": Method("gating", {"epochs": 14}),
    "Concat-MLP": Method("concat_mlp", {"epochs": 4}),
    "AFW-Net-Adapted": Method("uncertainty_weighting", {"epochs": 7, "order": _TOKEN_ORDER}),
    "CMA-Fusion": Method("cross_modal_attention", {"epochs": 4, "order": _TOKEN_ORDER}),
    "GTCS-Fusion": Method("cost_sensitive", {"epochs": 4, "validation_groups": cost_feedback_sequences}),
    "RAMF": Method("ramf", {"epochs": 14}),
}
ABLATIONS: dict[str, Method] = {
    "No silence evidence": Method("ramf", {"silence": False}),
    "No trajectory stream": Method("ramf", prepare=lambda c: c.drop_modality("track")),
    "Constant reliability": Method("ramf", {"dynamic": False}),
    "No scene statistics": Method("ramf", prepare=lambda c: c.without_scene_descriptors()),
    "No reliability loss": Method("ramf", {"mu": 0.0}),
    "Unbounded weights": Method("ramf", {"mu": 0.0, "bounded": False}),
}
ALL = {**METHODS, **ABLATIONS}


def score_file(out: str | Path, setting: str, name: str, seed: int) -> Path:
    safe = "".join(ch if ch.isalnum() else "_" for ch in name).strip("_").lower()
    return Path(out, "scores", setting.replace("+", "_").lower(), f"{safe}_{seed}.npz")


def run(
    candidates: str | Path,
    out: str | Path,
    methods: Iterable[str] = tuple(METHODS),
    settings: Sequence[str] = ("known", *HELD_OUT),
    seeds: Sequence[int] = range(5),
    log: Callable[[str], None] = print,
) -> None:
    """Train methods and store calibrated log-odds on the evaluation sequences.

    ``settings`` contains ``"known"`` (all conditions in training) or the name of a held-out
    condition. Finished files are skipped, so an interrupted run can be resumed.
    """
    start = time.time()
    for setting in settings:
        held = setting in HELD_OUT
        train_on = [c for c in CONDITIONS if not held or c not in HELD_OUT[setting]]
        train = test = None
        for name in methods:
            method = ALL[name]
            for seed in seeds if method.learned else [0]:
                path = score_file(out, setting, name, seed)
                if path.exists():
                    continue
                if train is None:
                    train = load_candidates(candidates, train_on, TRAINING_SEQUENCES)
                    test = load_candidates(candidates, [setting] if held else train_on, EVALUATION_SEQUENCES)
                model = CrossFitted(method.factory(seed), FOLDS).fit(method.prepare(train))
                data = method.prepare(test)
                arrays = dict(log_odds=model.log_odds(data).astype(np.float32))
                if name == "RAMF":
                    r = model.predict(data)
                    arrays |= dict(position=r.position, silence=r.silence, reliability=r.reliability)
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, **arrays)
                log(f"[{time.time() - start:6.0f} s] {setting:12s} {name} (seed {seed})")


class _Store:
    """Stored scores of one setting."""

    def __init__(self, out, setting):
        self.out, self.setting = out, setting

    def seeds(self, name) -> list[int]:
        return [s for s in range(100) if score_file(self.out, self.setting, name, s).exists()]

    def load(self, name, key="log_odds") -> list[np.ndarray]:
        out = []
        for s in self.seeds(name):
            with np.load(score_file(self.out, self.setting, name, s), allow_pickle=False) as z:
                if key in z:
                    out.append(z[key].astype(float) if key != "log_odds" else z[key])
        return out


def _summary(evaluations, keys) -> dict[str, float]:
    per_seed = {k: [e.mean(k) for e in evaluations] for k in keys if k in evaluations[0].metrics}
    row = {k: float(np.mean(v)) for k, v in per_seed.items()}
    if len(evaluations) > 1:
        row |= {f"{k}_sd": float(np.std(v, ddof=1)) for k, v in per_seed.items() if k in ("mAP", "HRMR", "MR")}
    return row


def _table(data, store, names, lam, keys, subsets=None):
    """Mean metrics and mean detection flags per method."""
    rows, flags = {}, {}
    for name in names:
        scores = store.load(name)
        if not scores:
            continue
        rule = RiskRule(lam)
        ev = [evaluate(rule.score(z, data.risk), data, sigmoid(z), subsets=subsets) for z in scores]
        rows[name], flags[name] = _summary(ev, keys), np.mean([e.detected for e in ev], 0)
    return rows, flags


def _held_out_scores(out, data):
    """Scores of all held-out settings placed at the rows of their condition."""

    class Merged:
        def load(self, name, key="log_odds"):
            per = {c: _Store(out, c).load(name) for c in data.conditions}
            count = min((len(v) for v in per.values()), default=0)
            merged = []
            for s in range(count):
                z = np.full(len(data), -np.inf, np.float32)
                for k, c in enumerate(data.conditions):
                    z[data.condition == k] = per[c][s]
                merged.append(z)
            return merged

    return Merged()


def _intervals(flags, objects, reference="RAMF"):
    risky, rows = objects.risk >= 0.5, {}
    for name, f in flags.items():
        if name == reference:
            continue
        rows[name] = {
            "HRMR": paired_bootstrap(flags[reference], f, objects.group, risky),
            "MR": paired_bootstrap(flags[reference], f, objects.group),
        }
    return rows


def _subset(data: Candidates, keep_row, keep_object, frames: dict[int, int]) -> Candidates:
    c = data.select(keep_row)
    c.objects, c.frames = data.objects.select(keep_object), frames
    return c


def report(candidates: str | Path, out: str | Path, kitti: str | Path | None = None) -> dict:
    """Evaluate stored scores and write ``report.json`` and ``report.md``.

    ``kitti`` is the directory with the KITTI labels and GPS/IMU files. Without it, the tables that
    need raw annotations (stricter matching and safety subsets) are left out.
    """
    out, result = Path(out), {}
    keys = ("mAP", "rAP", "HRMR", "MR", "ECE", "SR", "AP/0", "AP/1")
    known = load_candidates(candidates, tuple(CONDITIONS), EVALUATION_SEQUENCES)
    held = load_candidates(candidates, tuple(HELD_OUT), EVALUATION_SEQUENCES)
    store, merged = _Store(out, "known"), _held_out_scores(out, held)

    result["known"], flags_known = _table(known, store, ALL, RULE.lam, keys)
    result["known_neutral"], _ = _table(known, store, ALL, 0.0, keys)
    result["held_out"], flags_held = _table(held, merged, ALL, RULE.lam, keys)
    result["held_out_neutral"], _ = _table(held, merged, ALL, 0.0, keys)
    if "RAMF" in flags_known:
        result["intervals_known"] = _intervals(flags_known, known.objects)
    if "RAMF" in flags_held:
        result["intervals_held_out"] = _intervals(flags_held, held.objects)
        result["held_out_by_condition"] = _by_condition(held, merged)

    drives = list(DETECTOR_UNSEEN_SEQUENCES)
    for label, data, scores in (("known", known, store), ("held_out", held, merged)):
        part = _subset(
            data,
            np.isin(data.group, drives),
            np.isin(data.objects.group, drives),
            {g: n for g, n in data.frames.items() if g in drives},
        )
        rows = np.isin(data.group, drives)
        result[f"detector_unseen_{label}"], _ = _table(part, _Rows(scores, rows), METHODS, RULE.lam, keys)

    result["position_error"] = _position_errors(known, store)
    result["reliability"] = _reliability(known, store)
    result["candidate_recall"] = float(np.isin(known.objects.object_id, known.object_id[known.usable]).mean())
    if kitti is not None:
        _with_annotations(result, candidates, kitti, known, held, store, merged, keys)

    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(result, indent=1))
    (out / "report.md").write_text(to_markdown(result))
    return result


class _Rows:
    def __init__(self, store, rows):
        self.store, self.rows = store, rows

    def load(self, name, key="log_odds"):
        return [z[self.rows] for z in self.store.load(name, key)]


def _by_condition(data, store):
    out = {}
    for name in METHODS:
        ev = [evaluate(RULE.score(z, data.risk), data) for z in store.load(name)]
        if ev:
            out[name] = {
                c: {k: float(np.mean([e.metrics[k][i] for e in ev])) for k in ("mAP", "HRMR", "MR")}
                for i, c in enumerate(data.conditions)
            }
    return out


def _with_annotations(result, candidates, kitti, known, held, store, merged, keys):
    from ..datasets.kitti.matching import MATCHING_RULES, rematch, safety_subsets

    for label, data, scores in (("known", known, store), ("held_out", held, merged)):
        table, columns = _raw_table(candidates, data.conditions)
        for rule in MATCHING_RULES:
            if rule == "standard":
                continue
            other = rematch(data, table, columns, rule, kitti)
            result[f"{rule}_{label}"], _ = _table(other, scores, METHODS, RULE.lam, keys)
    subsets = safety_subsets(known, kitti)
    names = tuple(f"MR/{k}" for k in subsets)
    result["safety"], _ = _table(known, store, METHODS, RULE.lam, names, subsets)
    result["safety_neutral"], _ = _table(known, store, METHODS, 0.0, names, subsets)


def _raw_table(candidates, conditions):
    tables, columns = [], None
    for c in conditions:
        with np.load(candidate_file(candidates, c), allow_pickle=False) as z:
            columns = tuple(z["columns"].tolist())
            t = z["table"]
        tables.append(t[np.isin(t[:, columns.index("sequence")], EVALUATION_SEQUENCES)])
    return np.concatenate(tables), columns


def _position_errors(data, store) -> dict:
    """Mean absolute and root-mean-square BEV error of correctly matched candidates in metres."""
    on, p, target = data.reports, data.positions, data.target_position
    error = p - target[:, None]
    c, s = np.cos(data.ray_angle), np.sin(data.ray_angle)
    along = error[..., 0] * c[:, None] + error[..., 1] * s[:, None]
    across = error[..., 1] * c[:, None] - error[..., 0] * s[:, None]
    e = np.stack([along, across], -1)
    track, distance = data.quality["track"], np.maximum(data.quality["lidar"][:, 0].astype(float), 1)
    track_std = np.maximum(track[:, 5].astype(float), 0.1)  # column "track.position_std"
    std = np.stack(
        [
            np.full((len(data), 2), 0.3),
            np.stack([0.1 * distance + 0.3, 0.012 * distance + 0.25], 1),
            np.stack([track_std, track_std], 1),
        ],
        1,
    )
    information = on[..., None] / std**2
    first = e[np.arange(len(data)), on.argmax(1)]
    methods = {
        "Averaging": [(e * on[..., None]).sum(1) / np.maximum(on.sum(1), 1)[:, None]],
        "Inverse variance": [(information * e).sum(1) / np.maximum(information.sum(1), 1e-9)],
        "LiDAR priority": [first],
        "RAMF": [q - target for q in store.load("RAMF", "position")],
    }
    matched, out = data.labels > 0, {}
    for name, errors in methods.items():
        if not errors:
            continue
        r = np.stack([np.hypot(*v.T) for v in errors])
        per = [r[:, matched & (data.condition == k)] for k in range(len(data.conditions))]
        out[name] = {
            "MAE": float(np.mean([v.mean() for v in per])),
            "RMSE": float(np.mean([np.sqrt((v**2).mean(1)).mean() for v in per])),
        }
    return out


def _reliability(data, store) -> dict:
    """Rank correlation between silence credibility and measured detection rate of each sensor."""
    from scipy.stats import spearmanr

    from ..degradation import smooth_level

    silence = store.load("RAMF", "silence")
    if not silence:
        return {}
    silence = np.mean(silence, 0)
    key = data.group * 10_000 + data.frame
    names, inverse = np.unique(key, return_inverse=True)
    levels = np.array([smooth_level(int(k % 10_000), int(k // 10_000)) for k in names])
    tercile = np.digitize(levels[inverse], np.quantile(np.unique(levels), [1 / 3, 2 / 3]))
    out = {}
    for m in ("lidar", "camera"):
        i, cells = data.modalities.index(m), []
        on = data.reports[:, i]
        for k in range(len(data.conditions)):
            for t in range(3):
                q = data.usable & (data.condition == k) & (tercile == t)
                cells.append((on[q & (data.labels > 0)].mean(), silence[q & ~on, i].mean()))
        a = np.array(cells)
        out[m] = {"rank_correlation": float(spearmanr(a[:, 0], a[:, 1])[0]), "cells": a.round(4).tolist()}
    return out


def _percent(row, key) -> str:
    if key not in row:
        return "–"
    text = f"{100 * row[key]:.1f}"
    return f"{text} ± {100 * row[key + '_sd']:.2f}" if f"{key}_sd" in row else text


def markdown_table(rows: dict[str, dict], keys: Sequence[str], headers: Sequence[str] | None = None) -> str:
    lines = ["| Method | " + " | ".join(headers or keys) + " |", "|---|" + "---:|" * len(keys)]
    lines += [f"| {n} | " + " | ".join(_percent(r, k) for k in keys) + " |" for n, r in rows.items()]
    return "\n".join(lines)


_TITLES = {
    "known": "Known degradation, common risk rule",
    "known_neutral": "Known degradation, without risk rule",
    "held_out": "Held-out degradation, common risk rule",
    "held_out_neutral": "Held-out degradation, without risk rule",
    "detector_unseen_known": "Detector-unseen drives, known degradation",
    "detector_unseen_held_out": "Detector-unseen drives, held-out degradation",
    "distance_known": "Matching distance 2 m / 1 m, known degradation",
    "distance_held_out": "Matching distance 2 m / 1 m, held-out degradation",
    "half_distance_known": "Matching distance 1 m / 0.5 m, known degradation",
    "half_distance_held_out": "Matching distance 1 m / 0.5 m, held-out degradation",
    "overlap_3d_known": "3D overlap 0.7 / 0.5, known degradation",
    "overlap_3d_held_out": "3D overlap 0.7 / 0.5, held-out degradation",
}


def to_markdown(result: dict) -> str:
    """Human-readable report."""
    parts = ["# KITTI benchmark report", "All values in percent. HRMR and MR at 0.5 false positives per frame.", ""]
    for name, title in _TITLES.items():
        if result.get(name):
            parts += [f"## {title}", markdown_table(result[name], ("mAP", "rAP", "HRMR", "MR", "ECE", "SR")), ""]
    for name, title in (("known", "known"), ("held_out", "held-out")):
        rows = result.get(f"intervals_{name}")
        if rows:
            parts += [f"## Reduction of miss rates by RAMF, {title} degradation (points, 95 % interval)"]
            parts += ["| Relative to | HRMR | MR |", "|---|---:|---:|"]
            for n, r in rows.items():
                cells = [f"{100 * v[0]:.1f} [{100 * v[1]:.1f}, {100 * v[2]:.1f}]" for v in (r["HRMR"], r["MR"])]
                parts.append(f"| {n} | {cells[0]} | {cells[1]} |")
            parts.append("")
    if result.get("safety"):
        keys = tuple(next(iter(result["safety"].values())))
        keys = tuple(k for k in keys if not k.endswith("_sd"))
        parts += ["## Miss rate on safety subsets, common risk rule", markdown_table(result["safety"], keys), ""]
    if result.get("position_error"):
        parts += ["## Position error in metres", "| Method | MAE | RMSE |", "|---|---:|---:|"]
        parts += [f"| {n} | {r['MAE']:.3f} | {r['RMSE']:.3f} |" for n, r in result["position_error"].items()]
        parts.append("")
    return "\n".join(parts)


def compare(result: dict, reference: dict, tolerance: float = 5e-4) -> list[str]:
    """Differences between a report and reference values that exceed ``tolerance``."""
    issues = []
    for table, rows in reference.items():
        for name, row in rows.items():
            for key, value in row.items():
                got = result.get(table, {}).get(name, {}).get(key)
                if got is None:
                    issues.append(f"{table}/{name}/{key}: missing")
                elif abs(got - value) > tolerance:
                    issues.append(f"{table}/{name}/{key}: {got:.4f} instead of {value:.4f}")
    return issues
