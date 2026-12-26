import os
from pathlib import Path

import pytest

from ramf.datasets import make_synthetic


@pytest.fixture(scope="session")
def train():
    return make_synthetic(groups=6, frames=60, seed=0)


@pytest.fixture(scope="session")
def test():
    return make_synthetic(groups=3, frames=60, seed=1)


@pytest.fixture(scope="session")
def kitti_candidates() -> Path:
    """Directory with the candidate archive of the release. Set RAMF_CANDIDATES to run these tests."""
    root = os.environ.get("RAMF_CANDIDATES")
    if not root:
        pytest.skip("RAMF_CANDIDATES is not set")
    return Path(root)
