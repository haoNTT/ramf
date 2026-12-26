# RAMF

Risk-aware multimodal fusion for object detection under sensor degradation.

RAMF fuses object candidates from several sensors in log-odds space. A sensor contributes evidence when it
reports a candidate and also when it stays silent. Both contributions are weighted by a reliability that is
predicted from the current state of the sensor, so a LiDAR that misses an object counts for much less in fog than
in clear air. A separate decision rule takes the collision risk of each object into account.

![Overview](docs/images/architecture.png)

## Installation

```bash
git clone https://github.com/haoNTT/ramf.git
cd ramf
pip install -e .
ramf demo
```

Python >= 3.10, CPU only is fine. `ramf demo` trains a few models on synthetic data and takes about 30 seconds.
Extras: `image` (OpenCV, for image degradation), `kitti` (raw KITTI data), `camera` (YOLO detector).

## Usage

```python
from ramf import RAMF, Candidates, CrossFitted, RiskRule

data = Candidates.from_scores(
    scores={"radar": radar_score, "camera": camera_score},  # NaN: sensor did not report the candidate
    quality={"radar": radar_state, "camera": camera_state},  # (n, d) descriptors of the sensor state
    labels=labels,
    group=recording_id,
)
model = CrossFitted(RAMF, folds=2).fit(data)

z = model.log_odds(data)  # calibrated
out = model.predict(data)  # reliabilities, silence credibilities, contribution of each sensor
report = RiskRule(lam=4.0).decide(z, risk)
```

`RiskRule` only needs calibrated log-odds and a risk value in [0, 1], so it can be used with other detectors.
`CollisionRisk` computes such a value from position, velocity and ego motion.

For camera, LiDAR and tracks there is a complete pipeline with pretrained weights:

```python
from ramf.pipeline import CandidateBuilder, OnlineFusion
from ramf.pretrained import load_pretrained, load_pretrained_lift

fusion = OnlineFusion(CandidateBuilder(load_pretrained_lift()), load_pretrained())
for frame in frames:  # ramf.pipeline.FrameInput
    objects = fusion.step(frame)
```

More in [`examples/`](examples), [docs/method.md](docs/method.md) and [docs/custom_data.md](docs/custom_data.md).

## Results

KITTI tracking, object existence, averaged over Clear, Fog, Night, Blur, Beam and Night+Beam (known) or over the
four leave-one-degradation-out splits (held out). MR is the miss rate and HRMR the miss rate of high-risk objects,
both at 0.5 false positives per frame with `lam=4`. Learned methods: mean of five seeds, in percent.

| Method | mAP known | HRMR known | MR known | mAP held out | HRMR held out | MR held out |
|---|---:|---:|---:|---:|---:|---:|
| Evidential (`dempster_shafer`) | 86.9 | 12.3 | 25.8 | 87.4 | 12.0 | 25.5 |
| ProbEn (`proben`) | 88.8 | 8.1 | 19.7 | 89.2 | 7.7 | 19.3 |
| Score averaging (`score_averaging`) | 89.6 | 7.2 | 19.6 | **90.0** | **6.6** | 19.3 |
| Gating network (`gating`) | 87.8 | 10.3 | 22.1 | 84.9 | 13.8 | 27.4 |
| Concat-MLP (`concat_mlp`) | 90.9 | 7.6 | 16.0 | 89.8 | 8.7 | 18.5 |
| AFW-Net-Adapted (`uncertainty_weighting`) | **91.0** | 6.9 | 16.0 | 89.7 | 8.2 | 18.4 |
| CMA-Fusion (`cross_modal_attention`) | **91.0** | 7.0 | **15.6** | 89.3 | 9.0 | 19.2 |
| GTCS-Fusion (`cost_sensitive`) | 90.8 | **6.7** | 16.2 | 89.6 | 7.9 | 18.8 |
| **RAMF** (`ramf`) | 90.7 | 7.4 | 16.6 | **90.0** | 7.4 | **17.5** |

The degradations are simulated on the raw images and scans. mAP uses centre-distance matching, so it is not
comparable to the KITTI 3D detection benchmark. AFW-Net-Adapted, CMA-Fusion and GTCS-Fusion are object-level
re-implementations of published ideas; the references are in the docstrings of
[`tokens.py`](src/ramf/models/tokens.py) and [`networks.py`](src/ramf/models/networks.py).

<img src="docs/images/shift.png" width="48%"> <img src="docs/images/reliability.png" width="48%">

See [docs/kitti.md](docs/kitti.md) for reproducing these numbers.

## Tests

```bash
pip install -e ".[dev]"
pytest
RAMF_CANDIDATES=/path/to/candidates pytest -m "slow or not slow"  # also retrains every method on KITTI
```

## License

MIT for the code. The pretrained weights and the KITTI candidate archive are derived from KITTI and fall under
CC BY-NC-SA 3.0 (no commercial use). The optional YOLO detector depends on Ultralytics, which is AGPL-3.0.
Details in [THIRD_PARTY.md](THIRD_PARTY.md).
