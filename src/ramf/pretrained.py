"""Weights trained on the KITTI training sequences of the benchmark (six sensing conditions, seed 0)."""

from __future__ import annotations

import io
from importlib.resources import files

import numpy as np

from .calibration import CrossFitted
from .models import RAMF
from .pipeline import GroundPlaneLift

__all__ = ["load_pretrained", "load_pretrained_lift"]


def _asset(name: str) -> io.BytesIO:
    return io.BytesIO(files("ramf").joinpath("assets", name).read_bytes())


def load_pretrained() -> CrossFitted:
    """Calibrated RAMF model for the reference camera, LiDAR and trajectory pipeline."""
    with np.load(_asset("kitti_pipeline.npz"), allow_pickle=False) as z:
        slope, offset = z["calibration"]
    return CrossFitted.from_parts(RAMF.load(_asset("kitti_ramf.npz")), slope, offset)


def load_pretrained_lift() -> GroundPlaneLift:
    """Ground-plane lifting of camera boxes, fitted for the KITTI camera."""
    with np.load(_asset("kitti_pipeline.npz"), allow_pickle=False) as z:
        return GroundPlaneLift(z["lift"])
