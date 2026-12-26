"""Shared mini-batch loop. All learned models use the same optimizer and schedule."""

from __future__ import annotations

import functools
from collections.abc import Callable

import numpy as np
import torch
from torch import nn

LEARNING_RATE = 4e-3
BATCH_SIZE = 2048


def single_threaded(function):
    """Run ``function`` with one PyTorch thread and restore the previous setting afterwards.

    The networks are tiny, so more threads do not make them faster. One thread also makes results
    reproducible bit by bit.
    """

    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            return function(*args, **kwargs)
        finally:
            torch.set_num_threads(threads)

    return wrapped


def standardize(x: np.ndarray, stats=None):
    """Standardize columns and clip to five standard deviations. Returns the array and the statistics."""
    x = np.asfortranarray(x, np.float32)  # contiguous columns: accurate pairwise summation in mean and std
    if stats is None:
        stats = (x.mean(0), x.std(0) + 1e-6) if len(x) else (np.zeros(x.shape[1]), np.ones(x.shape[1]))
    return np.ascontiguousarray(((x - stats[0]) / stats[1]).clip(-5, 5), np.float32), stats


def class_columns(classes: np.ndarray, n_classes: int) -> np.ndarray:
    """One-hot classes without the first column, so a two-class problem adds a single input."""
    return np.eye(n_classes, dtype=np.float32)[classes][:, 1:]


def run_epochs(
    module: nn.Module,
    index: np.ndarray,
    loss: Callable[[torch.Tensor, int], torch.Tensor],
    epochs: int,
    seed: int,
    clip: float | None,
    lr: float = LEARNING_RATE,
    batch_size: int = BATCH_SIZE,
    on_epoch_end: Callable[[int], None] | None = None,
) -> None:
    """AdamW with a one-cycle schedule over random mini-batches of ``index``."""
    rng = np.random.default_rng(seed)
    n_batches = len(index) // batch_size + 1
    optimizer = torch.optim.AdamW(module.parameters(), lr, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, total_steps=epochs * n_batches + 1)
    for epoch in range(epochs):
        for batch in np.array_split(rng.permutation(index), n_batches):
            value = loss(torch.from_numpy(batch), epoch)
            optimizer.zero_grad()
            value.backward()
            if clip is not None:
                nn.utils.clip_grad_norm_(module.parameters(), clip)
            optimizer.step()
            schedule.step()
        if on_epoch_end is not None:
            on_epoch_end(epoch)
    module.eval()
