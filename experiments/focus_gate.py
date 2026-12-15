"""A one-number focus gate for the AutoSegment baseline.

cp-anywhere ships no focus rule: its stage-0 quality gate needs bounds that the
user supplies. This module supplies the simplest one, a single threshold on the
FocusScore measurement, fitted on the pilot training wells only. Validation
wells check it, and nothing else is tuned. It is then applied unchanged to the
pilot test fields and to the light-sheet z-sweep.

    python -m experiments.focus_gate run <benchmark dir> <light-sheet panel> <out.json>
"""

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from experiments import lsfm_focus
from experiments.benchmark import _metrics
from experiments.pilot_arms import QC, _fixed_outputs, pilot_test_records
from morphcerna.evaluation import qc_metrics
from morphcerna.experiment import QC_CLASSES
from morphcerna.features import FEATURE_MAP

FOCUS_COLUMN = list(FEATURE_MAP).index("focus_score")
IN_FOCUS, OUT_OF_FOCUS = (
    QC_CLASSES.index(name) for name in ("in_focus", "out_of_focus")
)
TASK = "image_qc"


def one_hot(labels: NDArray) -> NDArray:
    """Hard decisions as probabilities, the way the fixed recipe reports them."""
    out = np.zeros((len(labels), len(QC_CLASSES)))
    out[np.arange(len(labels)), labels] = 1.0
    return out


def decide(scores: NDArray, threshold: float, *, lower_is_blurred: bool) -> NDArray:
    """Label each field; a missing focus score counts as out of focus."""
    scores = np.asarray(scores, dtype=float)
    finite = np.isfinite(scores)
    blurred = scores < threshold if lower_is_blurred else scores > threshold
    return np.where(finite & ~blurred, IN_FOCUS, OUT_OF_FOCUS).astype(int)


def _macro_f1(y: NDArray, labels: NDArray) -> float:
    return float(qc_metrics(y, one_hot(labels))["macro_f1"])


def fit_gate(scores: NDArray, y: NDArray) -> dict:
    """Pick the threshold and direction with the best macro F1 on the fit rows."""
    scores = np.asarray(scores, dtype=float)
    finite = np.unique(scores[np.isfinite(scores)])
    if len(finite) < 2:  # noqa: PLR2004
        raise ValueError("the gate needs at least two distinct focus scores")
    best: tuple[float, float, bool] | None = None
    for threshold in (finite[:-1] + finite[1:]) / 2:
        for lower in (True, False):
            value = _macro_f1(
                y, decide(scores, float(threshold), lower_is_blurred=lower)
            )
            if best is None or value > best[0]:
                best = (value, float(threshold), lower)
    assert best is not None
    return {
        "threshold": best[1],
        "lower_is_blurred": best[2],
        "train_macro_f1": best[0],
    }


def _split(path: Path) -> tuple[NDArray, NDArray]:
    with np.load(path, allow_pickle=False) as data:
        return data[TASK][:, FOCUS_COLUMN], data[f"{TASK}_y"]


def run(bench: Path, panel: Path, out: Path) -> dict:
    """Fit on the training wells, check on validation, apply to test and light sheet."""
    gate = fit_gate(*_split(bench / "kev-input-train.npz"))
    check, y_check = _split(bench / "kev-input-validation.npz")
    gate["validation_macro_f1"] = _macro_f1(
        y_check,
        decide(check, gate["threshold"], lower_is_blurred=gate["lower_is_blurred"]),
    )
    rule = json.loads((bench / "models/fixed/image_qc/rule.json").read_text())
    gate["fixed_recipe_threshold"] = float(rule["threshold"])
    records, inputs = pilot_test_records(bench)
    labels = decide(
        inputs[TASK][:, FOCUS_COLUMN],
        gate["threshold"],
        lower_is_blurred=gate["lower_is_blurred"],
    )
    fixed = _fixed_outputs(bench)
    pilot = _metrics(records, {**fixed, TASK: one_hot(labels)})[QC]
    description = json.loads((panel / "panel.json").read_text())
    offsets = np.array([p["offset_um"] for p in description["planes"]], dtype=float)
    with np.load(panel / "inputs.npz", allow_pickle=False) as data:
        planes = data[TASK][:, FOCUS_COLUMN]
    sweep = decide(planes, gate["threshold"], lower_is_blurred=gate["lower_is_blurred"])
    truth = lsfm_focus.labels_at(offsets, description["tolerance_um"])
    probabilities = one_hot(sweep)
    result = {
        "scope": (
            "AutoSegment stage-0 focus gate: one FocusScore threshold fitted on "
            "pilot training wells; frozen on the pilot test fields and the "
            "light-sheet set"
        ),
        "gate": gate,
        "missing_focus_scores": {
            "pilot_test": int((~np.isfinite(inputs[TASK][:, FOCUS_COLUMN])).sum()),
            "light_sheet": int((~np.isfinite(planes)).sum()),
        },
        "pilot_test": pilot,
        "light_sheet": {
            "scores": lsfm_focus.qc_metrics(truth, probabilities),
            "defocus_errors": lsfm_focus.defocus_errors({TASK: probabilities}, offsets),
            "planes": len(offsets),
        },
    }
    with out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return result


def main() -> None:
    """Run the gate from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run",))
    parser.add_argument("bench", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = run(args.bench, args.panel, args.out)
    print(
        json.dumps(
            {
                "gate": result["gate"],
                "pilot_macro_f1": result["pilot_test"]["overall"]["macro_f1"],
                "light_sheet_macro_f1": result["light_sheet"]["scores"]["macro_f1"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
