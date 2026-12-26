import numpy as np
import pytest

from ramf import degradation as deg
from ramf.descriptors import returns_in_regions, scan_statistics


@pytest.fixture
def scan():
    rng = np.random.default_rng(0)
    r, a, e = rng.uniform(3, 60, 20_000), rng.uniform(-0.7, 0.7, 20_000), np.radians(rng.uniform(-24.9, 2, 20_000))
    xyz = np.stack([r * np.cos(e) * np.cos(a), r * np.cos(e) * np.sin(a), r * np.sin(e)], 1)
    return np.c_[xyz, rng.uniform(0, 0.6, 20_000)]


def test_level_is_smooth_and_bounded():
    s = np.array([deg.smooth_level(f, 7) for f in range(400)])
    assert s.min() >= 0.2 and s.max() <= 1.0 and np.abs(np.diff(s)).max() < 0.03


def test_lidar_degradation_removes_far_returns_and_beams(scan):
    fog = deg.lidar_fog(scan, 1.0, np.random.default_rng(0))
    assert len(fog) < len(scan) and np.linalg.norm(fog[:, :3], axis=1).mean() < 30
    beam = deg.beam_loss(scan, 1.0, np.random.default_rng(0))
    assert len(beam) < 0.3 * len(scan)
    assert scan_statistics(beam)[4] < scan_statistics(scan)[4]
    before = scan.copy()
    deg.lidar_fog(scan, 0.5, np.random.default_rng(0))
    assert np.array_equal(scan, before)


def test_image_degradation():
    cv2 = pytest.importorskip("cv2")
    from ramf.descriptors import image_statistics

    image = np.random.default_rng(0).integers(0, 255, (376, 1240, 3), np.uint8)
    image = cv2.GaussianBlur(image, (0, 0), 2)
    clean = image_statistics(image)
    night = image_statistics(deg.image_night(image, 0.8, np.random.default_rng(0)))
    blur = image_statistics(deg.image_motion_blur(image, 0.8))
    fog = image_statistics(deg.image_fog(image, np.full(image.shape[:2], 40.0), 0.8))
    assert night[0] < clean[0] and blur[2] < clean[2] and fog[1] < clean[1] and fog[3] > clean[3]


def test_returns_in_regions():
    uv, depth = np.array([[50.0, 50], [51, 51], [52, 50], [500, 50]]), np.array([10.0, 10.2, 30, 10])
    assert returns_in_regions(uv, depth, np.array([[0, 0, 100, 100.0]])).tolist() == [2]
