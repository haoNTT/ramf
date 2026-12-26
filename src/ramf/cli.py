"""Command line interface: ``ramf --help``."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

from . import __version__


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ramf", description="Risk-aware multimodal fusion.")
    p.add_argument("--version", action="version", version=f"ramf {__version__}")
    commands = p.add_subparsers(dest="command", required=True)

    commands.add_parser("models", help="list all registered fusion models")

    demo = commands.add_parser("demo", help="compare models on synthetic data, no download needed")
    demo.add_argument("--held-out", default="camera", help="sensor whose degradation is absent from training")
    demo.add_argument("--seed", type=int, default=0)

    kitti = commands.add_parser("kitti", help="KITTI benchmark").add_subparsers(dest="step", required=True)
    s = kitti.add_parser("download", help="fetch the required scans and images")
    s.add_argument("--root", required=True, help="directory with calib, oxts, label_02, velodyne, image_02")

    s = kitti.add_parser("detect", help="run a detector on degraded data")
    s.add_argument("sensor", choices=("camera", "lidar"))
    s.add_argument("--degradation", required=True, choices=("clean", "fog", "night", "blur", "beam"))
    s.add_argument("--root", required=True)
    s.add_argument("--detections", required=True, help="output directory")
    s.add_argument("--weights", required=True, help="YOLO weights, or the clone of the PointPillars repository")

    s = kitti.add_parser("build", help="associate detections and build candidate tables")
    s.add_argument("--root", required=True)
    s.add_argument("--detections", required=True)
    s.add_argument("--candidates", required=True, help="output directory")

    s = kitti.add_parser("run", help="train methods and store their scores")
    s.add_argument("--candidates", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--methods", default="main", help="'main', 'ablations', 'all' or comma-separated names")
    s.add_argument("--settings", default="known,Fog,Night,Blur,Beam")
    s.add_argument("--seeds", type=int, default=5)
    s.add_argument("--plugin", action="append", default=[], help="Python module that registers further methods")

    s = kitti.add_parser("report", help="evaluate stored scores and write report.md and report.json")
    s.add_argument("--candidates", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--root", help="KITTI directory; enables stricter matching rules and safety subsets")
    s.add_argument("--reference", help="JSON file with reference values to compare against")
    s.add_argument("--plugin", action="append", default=[])
    return p


def _models() -> int:
    from .models import available_models

    print("\n".join(available_models()))
    return 0


def _demo(args) -> int:
    from .benchmarks.synthetic import compare_models

    print(compare_models(held_out=args.held_out, seed=args.seed))
    return 0


def _kitti(args) -> int:
    if args.step == "download":
        from .datasets.kitti.raw import download

        for kind in ("velodyne", "image_2"):
            download(args.root, kind)
    elif args.step == "detect":
        from .datasets.kitti import build

        if args.sensor == "camera":
            from .detectors.yolo import YoloDetector

            build.detect_camera(args.root, args.detections, args.degradation, YoloDetector(args.weights))
        else:
            from .detectors.pointpillars import PointPillarsDetector

            build.detect_lidar(args.root, args.detections, args.degradation, PointPillarsDetector(args.weights))
    elif args.step == "build":
        from .datasets.kitti import CONDITIONS, build

        lift = build.fit_lift(args.root, build.load_camera_detections(args.detections, "clean"))
        for condition in CONDITIONS:
            print(build.build_condition(args.root, args.detections, args.candidates, condition, lift), flush=True)
    elif args.step == "run":
        from .benchmarks import kitti

        _load_plugins(args.plugin)
        groups = {"main": kitti.METHODS, "ablations": kitti.ABLATIONS, "all": kitti.ALL}
        names = list(groups[args.methods]) if args.methods in groups else args.methods.split(",")
        unknown = [n for n in names if n not in kitti.ALL]
        if unknown:
            print(f"unknown methods {unknown}; available: {list(kitti.ALL)}", file=sys.stderr)
            return 2
        settings = args.settings.split(",")
        kitti.run(args.candidates, args.out, names, settings, range(args.seeds), lambda m: print(m, flush=True))
    else:
        from .benchmarks import kitti

        _load_plugins(args.plugin)
        result = kitti.report(args.candidates, args.out, args.root)
        print(Path(args.out, "report.md").read_text())
        if args.reference:
            issues = kitti.compare(result, json.loads(Path(args.reference).read_text()))
            print("\n".join(issues) if issues else "All values agree with the reference.")
            return int(bool(issues))
    return 0


def _load_plugins(names) -> None:
    sys.path.insert(0, str(Path.cwd()))
    for name in names:
        importlib.import_module(name)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    return {"models": lambda _: _models(), "demo": _demo, "kitti": _kitti}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
