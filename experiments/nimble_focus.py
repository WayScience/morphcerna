"""Score Nimble's answers to the focus question.

Nimble was asked, for each field, whether the image is in focus, using only the
11 frozen measurements. This module folds the two choice probabilities into the
project's focus classes and scores them with the same functions as every other
model: the pilot test fields through the benchmark metrics, and the light-sheet
z-sweep through the light-sheet metrics.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from experiments import lsfm_focus
from experiments.benchmark import _metrics
from experiments.nimble_prompt import FOCUS_CHOICES
from experiments.pilot_arms import QC, _fixed_outputs, pilot_test_records
from morphcerna.evaluation import qc_metrics
from morphcerna.experiment import QC_CLASSES

TASK = "image_qc"


def probabilities(answers: dict, count: int) -> NDArray:
    """One row per field: in focus, then out of focus."""
    requests = answers["requests"]
    if answers.get("task") != TASK:
        raise ValueError("these answers are not for the focus question")
    if len(requests) != count:
        raise ValueError(f"expected {count} Nimble answers, got {len(requests)}")
    out = np.zeros((count, len(FOCUS_CHOICES)))
    for position in range(count):
        item = requests[str(position)]
        if item["row"] != position:
            raise ValueError(f"Nimble answer out of order at row {position}")
        choices = item["response"]["answers"]["decision"]["probabilities"]
        if set(choices) != set(FOCUS_CHOICES):
            raise ValueError(f"unexpected focus choices: {sorted(choices)}")
        for label, value in choices.items():
            out[position, FOCUS_CHOICES.index(label)] = value
    return out / out.sum(axis=1, keepdims=True)


def answer_counts(values: NDArray) -> dict[str, int]:
    """How many fields Nimble put in each focus class."""
    counts = Counter(QC_CLASSES[i] for i in values.argmax(axis=1))
    return {name: counts.get(name, 0) for name in QC_CLASSES}


def _write(path: Path, value: object) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def pilot(args: argparse.Namespace) -> None:
    """Score the pilot test fields' focus decisions."""
    records, _ = pilot_test_records(args.bench)
    receipt = json.loads((args.bench / "metrics.json").read_text())
    count = sum(1 for row in records if row["qc_label"] is not None)
    answers = json.loads(args.answers.read_text())
    values = probabilities(answers, count)
    score = _metrics(records, {**_fixed_outputs(args.bench), TASK: values})[QC]
    _write(
        args.out,
        {
            "scope": (
                "pilot test fields; Bespoke-Nimble-9B-v3 answers the focus question "
                "from the 11 frozen measurements"
            ),
            "test_table_sha256": receipt["split_audit"]["tables"]["test"]["sha256"],
            "model_revision": answers["model_revision"],
            "results": {args.arm: {QC: score}},
            "answer_counts": {args.arm: answer_counts(values)},
        },
    )
    print(json.dumps({args.arm: round(score["overall"]["macro_f1"], 4)}))


def lsfm(args: argparse.Namespace) -> None:
    """Score the light-sheet z-sweep's focus decisions."""
    panel = json.loads((args.panel / "panel.json").read_text())
    offsets = np.array([p["offset_um"] for p in panel["planes"]], dtype=float)
    truth = lsfm_focus.labels_at(offsets, panel["tolerance_um"])
    models, errors, counts, revisions = {}, {}, {}, {}
    for arm, path in args.answers:
        answers = json.loads(Path(path).read_text())
        values = probabilities(answers, len(offsets))
        models[arm] = qc_metrics(truth, values)
        errors[arm] = lsfm_focus.defocus_errors({TASK: values}, offsets)
        counts[arm] = answer_counts(values)
        revisions[arm] = answers["model_revision"]
    _write(
        args.out,
        {
            "scope": (
                "frozen light-sheet panel; Bespoke-Nimble-9B-v3 answers the focus "
                "question from the 11 frozen measurements"
            ),
            "model_revision": revisions,
            "scores": {"models": models, "defocus_errors": errors, "n": len(offsets)},
            "answer_counts": counts,
        },
    )
    print(json.dumps({arm: round(row["macro_f1"], 4) for arm, row in models.items()}))


def main() -> None:
    """Run one stage from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    one = stages.add_parser("pilot")
    one.add_argument("bench", type=Path)
    one.add_argument("answers", type=Path)
    one.add_argument("out", type=Path)
    one.add_argument("--arm", required=True)
    two = stages.add_parser("lsfm")
    two.add_argument("panel", type=Path)
    two.add_argument("out", type=Path)
    two.add_argument("--answers", nargs=2, action="append", required=True)
    args = parser.parse_args()
    {"pilot": pilot, "lsfm": lsfm}[args.stage](args)


if __name__ == "__main__":
    main()
