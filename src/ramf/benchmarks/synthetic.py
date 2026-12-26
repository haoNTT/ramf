"""Small comparison on synthetic data. It checks the installation and illustrates the protocol."""

from __future__ import annotations

from collections.abc import Sequence

from ..calibration import CrossFitted
from ..datasets.synthetic import make_synthetic
from ..metrics import evaluate
from ..models import create_model
from ..risk import RiskRule
from .kitti import markdown_table

__all__ = ["compare_models"]

RULES = ("score_averaging", "max_score", "proben", "dempster_shafer")
#: The synthetic set is small, so all networks train for more epochs than on KITTI.
EPOCHS = dict.fromkeys(("gating", "concat_mlp", "cost_sensitive", "cross_modal_attention", "ramf"), 40)
DEFAULT_MODELS = ("score_averaging", "proben", "concat_mlp", "cross_modal_attention", "ramf")


def compare_models(
    models: Sequence[str] = DEFAULT_MODELS, held_out: str = "camera", seed: int = 0, lam: float = 4.0
) -> str:
    """Train on all conditions except the degradation of ``held_out`` and test with and without it."""
    modalities = ("radar", "camera", "map")
    if held_out not in modalities:
        raise ValueError(f"held_out must be one of {modalities}")
    known = tuple(c for c in ("clear", *modalities) if c != held_out)
    train = make_synthetic(known, modalities, seed=seed)
    tests = {
        "known": make_synthetic(known, modalities, groups=4, seed=seed + 1),
        "held out": make_synthetic((held_out,), modalities, groups=4, seed=seed + 2),
    }
    rule, parts = RiskRule(lam), []
    rows: dict[str, dict] = {name: {} for name in tests}
    for name in models:
        options = {} if name in RULES or name not in EPOCHS else {"seed": seed, "epochs": EPOCHS[name]}
        model = CrossFitted(lambda name=name, options=options: create_model(name, **options)).fit(train)
        for label, test in tests.items():
            z = model.log_odds(test)
            e = evaluate(rule.score(z, test.risk), test, model.predict_proba(test))
            rows[label][name] = {k: e.mean(k) for k in ("mAP", "HRMR", "MR", "ECE")}
    for label in tests:
        parts += [f"Degradation {label} (synthetic data, percent)", ""]
        parts += [markdown_table(rows[label], ("mAP", "HRMR", "MR", "ECE")), ""]
    return "\n".join(parts)
