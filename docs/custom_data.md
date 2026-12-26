# Using other sensors, models and datasets

## Sensors

See `examples/02_custom_sensors.py`. Each modality needs a score (NaN if it did not report the candidate) and a
descriptor array. The descriptors are also needed for silent sensors, so they should describe the location of the
candidate (range, occlusion, image size) and the state of the sensor (brightness, number of returns), not the
detection. Generic statistics transfer better to new conditions than flags like `is_fog`.

`Candidates` also accepts `agreement`, `environment`, `positions` and `risk`.

## Models

```python
from ramf import FusionModel, register_model


@register_model("my_model")
class MyModel(FusionModel):
    def fit(self, data): ...
    def log_odds(self, data): ...
```

To run it on the KITTI benchmark, put this in `my_plugin.py`:

```python
from ramf.benchmarks import kitti
import my_model

kitti.METHODS["My model"] = kitti.ALL["My model"] = kitti.Method("my_model")
```

```bash
ramf kitti run --plugin my_plugin --methods "My model" --candidates candidates --out results
ramf kitti report --plugin my_plugin --candidates candidates --out results
```

Models with random initialization take a `seed` argument. For deterministic ones pass `learned=False` to
`kitti.Method`.

## Detectors

`CandidateBuilder` works on arrays, see `ramf.pipeline.FrameInput` for the layout. The distance estimate for camera
boxes has to be refitted for a new camera:

```python
from ramf.pipeline import GroundPlaneLift

lift = GroundPlaneLift([0] * 12, bottom=0.99 * image_height, border=(5, image_width - 12))
lift.fit(lift.features(boxes, classes, projection), log_forward_distance)
```

The pretrained weights are specific to the KITTI sensors.

## Datasets

`evaluate` needs `labels`, `instance`, `object_risk`, `ignore`, `condition`, `group`, `frame`, `frames` and an
`Objects` table. The table has to contain all labelled objects, including those without any candidate.
`ramf/datasets/synthetic.py` is a short example.
