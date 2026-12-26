# KITTI benchmark

Six conditions: Clear, Fog, Night, Blur, Beam (LiDAR beam loss) and Night+Beam. The degradation is applied to the
raw images and scans before the detectors run.

## From the candidate archive

`ramf-kitti-candidates-v1.zip` (32 MB, see Releases) contains the associated detections of all conditions.

```bash
ramf kitti run --candidates candidates --out results --methods main        # ~20 min, one core
ramf kitti run --candidates candidates --out results --methods ablations   # ~30 min
ramf kitti report --candidates candidates --out results --reference benchmarks/kitti/reference.json
```

`report` writes `report.md` and `report.json` and lists deviations from `reference.json` above 0.05 points. Runs are
deterministic on one machine; a different CPU or PyTorch version can change the second decimal. Add
`--root /path/to/kitti/training` to include the stricter matching rules and the safety subsets, which need the KITTI
labels.

## From raw data

Get the calibration, GPS/IMU and label files from the
[tracking page](https://www.cvlibs.net/datasets/kitti/eval_tracking.php) and unpack them to `training/calib`,
`training/oxts` and `training/label_02`. The scans and images that are used (7 GB) are fetched by the first command.

```bash
pip install -e ".[kitti,camera]"
export ROOT=data/kitti/training
ramf kitti download --root $ROOT

git clone https://github.com/zhulf0804/PointPillars ext/PointPillars
for d in clean fog night blur; do
  ramf kitti detect camera --degradation $d --root $ROOT --detections detections --weights yolo11s.pt
done
for d in clean fog beam; do
  ramf kitti detect lidar --degradation $d --root $ROOT --detections detections --weights ext/PointPillars
done
ramf kitti build --root $ROOT --detections detections --candidates candidates
```

The detectors take several hours on a CPU.

## Protocol

Sequences 1, 6, 8, 10, 12-16, 18 and 19 are used for evaluation and the other ten for training. Epochs, settings and
calibration are based on two folds of the training sequences. For the held-out results, one degradation is removed
from training and calibration, including the compound condition that contains it.

The PointPillars checkpoint was trained on the KITTI object benchmark, which shares 235 images with the 1,305
evaluation frames. Sequences 1, 8, 15 and 19 come from drives it has not seen. The report lists them separately.

Column names of the candidate files are in `ramf/schema.py`.
