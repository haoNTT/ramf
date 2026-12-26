"""Frame-by-frame fusion with the pretrained KITTI model.

A simulated ego vehicle drives at 8 m/s through a fog bank. A pedestrian stands near the path and a
car is parked farther ahead. Detections, camera and statistics are simulated, the model is real.
"""

import numpy as np

from ramf.geometry import Projection, project_boxes
from ramf.pipeline import CandidateBuilder, EgoState, FrameInput, OnlineFusion
from ramf.pretrained import load_pretrained, load_pretrained_lift
from ramf.risk import RiskRule

rng = np.random.default_rng(3)
SHAPE, DT, SPEED = (375, 1242), 0.3, 8.0
camera_matrix = np.array([[721.5, 0, 609.6, 0], [0, 721.5, 172.9, 0], [0, 0, 1, 0]])
lidar_to_camera = np.array([[0, -1, 0, 0], [0, 0, -1, -0.08], [1, 0, 0, -0.27], [0, 0, 0, 1.0]])
projection = Projection(camera_matrix, lidar_to_camera)

# Median scan and image statistics in clear air and in fog
SCAN = np.array([[0.986, 0.238, 0.0, 0.502, 0.672], [0.966, 0.079, 0.013, 0.290, 0.672]])
IMAGE = np.array([[0.333, 0.257, 7.439, 0.152, 2.017, -0.411], [0.587, 0.164, 5.996, 0.484, 1.409, -0.473]])
OBJECTS = [  # world position, size (w, l, h), class
    (np.array([42.0, 1.6]), (0.6, 0.8, 1.75), 1, "pedestrian"),
    (np.array([60.0, -4.5]), (1.7, 4.2, 1.5), 0, "car"),
]


def sense(ego: EgoState, fog: float) -> FrameInput:
    """Simulated detections. Fog removes LiDAR detections first and lowers all scores."""
    lidar, camera = [], []
    for world, size, cls, _ in OBJECTS:
        x, y = ego.to_ego(world[None])[0]
        if not 2 < x < 60:
            continue
        if rng.random() < 0.97 - 1.1 * fog * min(x / 25, 1):
            noise = rng.normal(0, 0.08, 2)
            lidar.append([0.85 - 0.35 * fog, x + noise[0], y + noise[1], -1.7, *size, 0.0, cls])
        if rng.random() < 0.95 - 0.35 * fog:
            box = project_boxes(np.array([[x, y, -1.7, *size, 0.0]]), projection, SHAPE)[0]
            camera.append([*box, 0.75 - 0.4 * fog, cls])
    if rng.random() < 0.25:  # clutter, seen by the camera only
        x, y = rng.uniform(10, 40), rng.uniform(-6, 6)
        box = project_boxes(np.array([[x, y, -1.7, 0.6, 0.8, 1.7, 0.0]]), projection, SHAPE)[0]
        camera.append([*box, rng.uniform(0.05, 0.3), 1])
    lidar, camera = np.array(lidar).reshape(-1, 9), np.array(camera).reshape(-1, 6)
    returns = 60 * (1 - 0.8 * fog)
    return FrameInput(
        lidar=lidar,
        camera=camera,
        ego=ego,
        projection=projection,
        image_shape=SHAPE,
        scan=(1 - fog) * SCAN[0] + fog * SCAN[1],
        image=(1 - fog) * IMAGE[0] + fog * IMAGE[1],
        lidar_returns=np.full(len(lidar), returns),
        camera_returns=np.full(len(camera), returns * 0.7),
    )


pipeline = OnlineFusion(CandidateBuilder(load_pretrained_lift(), dt=DT), load_pretrained(), RiskRule(4.0))
for k in range(15):
    t = k * DT
    fog = float(np.clip(1.4 * np.sin(np.pi * t / 4.2), 0, 1))
    frame = sense(EgoState(x=SPEED * t, speed=SPEED), fog)
    print(f"\nt = {t:3.1f} s, fog {fog:.1f}: {len(frame.lidar)} LiDAR and {len(frame.camera)} camera detections")
    for o in pipeline.step(frame):
        kind = "pedestrian" if o.cls else "car"
        weights = ", ".join(f"{m} {r:.2f}" for m, r in o.reliability.items())
        print(
            f"   {kind:10s} at ({o.position[0]:5.1f}, {o.position[1]:4.1f}) m  p = {o.probability:.2f}  "
            f"risk = {o.risk:.2f}  seen by {'+'.join(o.reported_by):18s} reliability: {weights}"
        )
