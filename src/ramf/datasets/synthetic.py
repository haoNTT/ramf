"""Synthetic multi-sensor candidates with controllable degradation.

The generator needs no download. It is meant for tests, tutorials and quick sanity checks of new
models. Results on this data say nothing about real sensors.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..data import Candidates, Objects

__all__ = ["make_synthetic"]


def make_synthetic(
    conditions: Sequence[str] = ("clear", "radar", "camera"),
    modalities: Sequence[str] = ("radar", "camera", "map"),
    groups: int = 8,
    frames: int = 120,
    objects_per_frame: int = 6,
    clutter_per_frame: int = 8,
    seed: int = 0,
) -> Candidates:
    """Simulate candidates of ``len(modalities)`` sensors.

    ``conditions`` lists the degraded sensors: ``"clear"`` degrades none, and a modality name degrades
    that sensor with a level that varies within each recording. A degraded sensor misses more objects,
    reports lower scores, and its single quality descriptor (a noisy health indicator) drops.
    """
    unknown = set(conditions) - {"clear"} - set(modalities)
    if unknown:
        raise ValueError(f"unknown conditions {sorted(unknown)}; use 'clear' or a modality name")
    rng = np.random.default_rng(seed)
    m, per_frame = len(modalities), objects_per_frame + clutter_per_frame
    n = groups * frames * per_frame

    group, frame, slot = (a.ravel() for a in np.indices((groups, frames, per_frame)))
    real = slot < objects_per_frame
    classes = (slot + group) % 2
    difficulty = rng.uniform(0, 1, n)  # stands for range and occlusion, known to all sensors
    risk = np.clip(rng.beta(0.6, 2.0, n) * (1.2 - difficulty), 0, 1)
    true_position = np.stack([5 + 55 * difficulty, rng.uniform(-10, 10, n)], 1)
    instance = np.where(real, (group * 100_000 + frame) * 100 + slot, -1)

    parts = []
    for k, degraded in enumerate(conditions):
        level = 0.5 + 0.5 * np.sin(2 * np.pi * frame / 45 + group)
        reports, log_odds, quality = np.zeros((n, m), bool), np.zeros((n, m)), {}
        positions = np.zeros((n, m, 2))
        for i, name in enumerate(modalities):
            loss = level if name == degraded else np.zeros(n)
            detect = np.where(real, 0.97 - 0.25 * difficulty - 0.75 * loss, 0.18)
            reports[:, i] = rng.random(n) < detect
            mean = np.where(real, 2.2 - 1.5 * difficulty - 1.5 * loss, -0.6)
            log_odds[:, i] = np.where(reports[:, i], mean + rng.normal(0, 1.0, n), 0)
            health = 1 - loss + rng.normal(0, 0.1, groups)[group] + rng.normal(0, 0.1, n)
            quality[name] = np.stack([difficulty, health], 1)
            positions[:, i] = true_position + rng.normal(0, 0.2 + 0.3 * i, (n, 2))
        keep = reports.any(1)
        labels = (real & keep).astype(float)
        c = Candidates(
            modalities=tuple(modalities),
            reports=reports,
            log_odds=log_odds,
            quality=quality,
            scene_columns=dict.fromkeys(modalities, (1,)),
            classes=classes,
            n_classes=2,
            risk=risk,
            positions=positions * reports[..., None],
            labels=labels,
            instance=np.where(keep, instance, -1),
            object_risk=np.where(real, risk, 0),
            target_position=true_position,
            condition=np.full(n, k),
            conditions=tuple(conditions),
            group=group,
            frame=frame,
        ).select(keep)
        c.objects = Objects(
            instance=instance[real],
            condition=np.full(real.sum(), k),
            classes=classes[real],
            risk=risk[real],
            group=group[real],
            frame=frame[real],
            track=slot[real],
            position=true_position[real],
        )
        c.frames = dict.fromkeys(range(groups), frames)
        parts.append(c)
    return Candidates.concatenate(parts)
