import numpy as np
import pytest

from ramf.geometry import Projection, image_iou, project_boxes
from ramf.pipeline import CandidateBuilder, EgoState, FrameInput, OnlineFusion
from ramf.pretrained import load_pretrained, load_pretrained_lift
from ramf.schema import SENSOR_COLUMNS

SHAPE = (375, 1242)
PROJECTION = Projection(
    np.array([[721.5, 0, 609.6, 0], [0, 721.5, 172.9, 0], [0, 0, 1, 0]]),
    np.array([[0, -1, 0, 0], [0, 0, -1, -0.08], [1, 0, 0, -0.27], [0, 0, 0, 1.0]]),
)
CLEAR = ([0.986, 0.238, 0.0, 0.502, 0.672], [0.333, 0.257, 7.439, 0.152, 2.017, -0.411])


def frame(position=(20.0, 0.5), lidar=True, camera=True, ego=None):
    box = np.array([[*position, -1.7, 0.6, 0.8, 1.75, 0.0]])
    image = project_boxes(box, PROJECTION, SHAPE)[0]
    lidar = np.array([[0.8, *box[0], 1]]) if lidar else np.zeros((0, 9))
    camera = np.array([[*image, 0.7, 1]]) if camera else np.zeros((0, 6))
    returns = np.full(1, 60.0)
    return FrameInput(
        lidar,
        camera,
        ego or EgoState(speed=5.0),
        PROJECTION,
        SHAPE,
        *CLEAR,
        returns[: len(lidar)],
        returns[: len(camera)],
    )


@pytest.fixture
def builder():
    return CandidateBuilder(load_pretrained_lift())


def column(built, name):
    return built.table[:, SENSOR_COLUMNS.index(name)]


def test_both_sensors_merge_into_one_candidate(builder):
    built = builder.step(frame())
    assert len(built) == 1
    assert column(built, "lidar.reported")[0] and column(built, "camera.reported")[0]
    assert not column(built, "track.reported")[0]  # the track is born after the first frame


def test_track_bridges_silence_and_expires(builder):
    for _ in range(4):
        builder.step(frame())
    built = builder.step(frame(lidar=False, camera=False))
    assert len(built) == 1 and column(built, "track.reported")[0] and column(built, "track.missed")[0] == 0
    for _ in range(6):
        built = builder.step(frame(lidar=False, camera=False))
    assert len(built) == 0 and builder.tracks == []


def test_ego_transform_round_trip():
    ego = EgoState(3.0, -2.0, 0.7, 5.0, 0.0)
    p = np.random.default_rng(0).normal(size=(5, 2))
    assert np.allclose(ego.to_ego(ego.to_world(p)), p)


def test_camera_lifting_is_roughly_metric():
    lift = load_pretrained_lift()
    for x in (10.0, 25.0, 45.0):
        box = project_boxes(np.array([[x, 0, -1.7, 1.7, 4.0, 1.5, 0.0]]), PROJECTION, SHAPE)
        assert abs(lift(box, np.array([0]), PROJECTION)[0, 0] - x) < 0.2 * x


def test_online_fusion_reports_the_pedestrian(builder):
    fusion = OnlineFusion(builder, load_pretrained())
    for k in range(4):
        objects = fusion.step(frame(position=(20 - 1.5 * k, 0.5), ego=EgoState(x=1.5 * k, speed=5.0)))
    assert len(objects) == 1
    o = objects[0]
    assert o.probability > 0.9 and o.cls == 1 and o.reported_by == ("lidar", "camera", "track")
    assert np.allclose(o.position, (15.5, 0.5), atol=0.5) and set(o.reliability) == {"lidar", "camera", "track"}
    fusion.reset()
    assert fusion.step(frame(lidar=False, camera=False)) == []


def test_image_iou_by_hand():
    a, b = np.array([[0, 0, 2, 2.0]]), np.array([[1, 1, 3, 3.0], [5, 5, 6, 6]])
    assert image_iou(a, b)[0] == pytest.approx([1 / 7, 0])
