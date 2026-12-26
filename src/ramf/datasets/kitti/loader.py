"""Load stored candidate tables."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ...data import Candidates
from ...schema import table_to_candidates
from .splits import CONDITIONS, FRAME_STEP, frames_of

__all__ = ["candidate_file", "load_candidates", "save_candidates"]


def candidate_file(root: str | Path, condition: str) -> Path:
    return Path(root) / f"candidates_{condition.replace('+', '_').lower()}.npz"


def save_candidates(root, condition: str, table: np.ndarray, columns, objects: np.ndarray) -> Path:
    """Store one condition as ``table``, ``columns`` and ``objects``."""
    path = candidate_file(root, condition)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, table=table.astype(np.float32), columns=np.array(columns), objects=objects.astype(np.float32)
    )
    return path


def load_candidates(
    root: str | Path, conditions: Sequence[str] = tuple(CONDITIONS), sequences: Sequence[int] = tuple(range(21))
) -> Candidates:
    """Candidates and ground truth of the given conditions and sequences."""
    tables, truths, k_table, k_truth, columns = [], [], [], [], None
    for k, name in enumerate(conditions):
        path = candidate_file(root, name)
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is missing. Download the candidate archive of the release or run `ramf kitti build`."
            )
        with np.load(path, allow_pickle=False) as z:
            table, truth, columns = z["table"], z["objects"], tuple(z["columns"].tolist())
        table = table[np.isin(table[:, columns.index("sequence")], sequences)]
        truth = truth[np.isin(truth[:, 0], sequences)]
        tables.append(table)
        truths.append(truth)
        k_table.append(np.full(len(table), k))
        k_truth.append(np.full(len(truth), k))
    return table_to_candidates(
        np.concatenate(tables),
        columns,
        condition=np.concatenate(k_table),
        conditions=tuple(conditions),
        objects=np.concatenate(truths),
        object_condition=np.concatenate(k_truth),
        frames={int(s): len(frames_of(s)) for s in sorted(sequences)},
        frame_step=FRAME_STEP,
    )
