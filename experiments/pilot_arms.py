"""Score the later arms on the pilot test fields and on Aitslab.

TabDPT, RealMLP, TabM, Mitra-v2 and Nimble were first scored on the external
panels only. This module gives them the same pilot test fields and the same
metrics as every earlier model (the `_metrics` function the benchmark used),
so they can sit in the same summary tables.

Every run first rebuilds the fixed recipe's stored pilot scores from the stored
test table. If those do not match, nothing is written.
"""

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from experiments.benchmark import _matrices, _metrics, _paths
from experiments.foundation_arms import ARMS, _json_write
from experiments.mitra_run import _impute
from experiments.nimble_arm import algorithm_probabilities
from morphcerna.evaluation import grouped_interval
from morphcerna.experiment import Record
from morphcerna.schemas import TASKS

SEG = "BBBC039v1"
QC = "BBBC006v1"
Outputs = dict[str, NDArray]


def pilot_test_records(bench: Path) -> tuple[list[Record], dict[str, NDArray]]:
    """Return the pilot test records and the model inputs for each task."""
    records = _paths(bench, "test")
    return records, {task: pair[0] for task, pair in _matrices(records).items()}


def _fixed_outputs(bench: Path) -> Outputs:
    with np.load(bench / "predictions" / "fixed-test.npz", allow_pickle=False) as data:
        return {task: data[task] for task in TASKS}


def _check_fixed(records: list[Record], fixed: Outputs, stored: dict) -> dict:
    """Rebuild the fixed recipe's pilot scores and compare them with the receipt."""
    rebuilt = _metrics(records, fixed)
    pairs = (
        (rebuilt[SEG]["chain_mean_f1"], stored[SEG]["chain_mean_f1"]),
        (rebuilt[SEG]["algorithm_regret"], stored[SEG]["algorithm_regret"]),
        (rebuilt[QC]["overall"]["macro_f1"], stored[QC]["overall"]["macro_f1"]),
    )
    if not all(np.isclose(a, b, rtol=0, atol=1e-9) for a, b in pairs):
        raise ValueError("pilot test rows do not reproduce the stored fixed scores")
    return rebuilt


def _pair_with_fixed(score: dict, fixed: dict) -> None:
    rows, base = score[SEG]["per_field"], fixed[SEG]["per_field"]
    if [r["image_id"] for r in rows] != [r["image_id"] for r in base]:
        raise ValueError("pilot fields are out of order")
    diffs = np.asarray(
        [a["instance_f1"] - b["instance_f1"] for a, b in zip(rows, base, strict=True)]
    )
    score[SEG]["paired_delta_vs_fixed"] = float(diffs.mean())
    score[SEG]["paired_delta_ci95_grouped"] = grouped_interval(
        diffs, [r["group"] for r in rows]
    )


def score_arms(
    bench: Path, arms: dict[str, Outputs], *, with_focus: bool = True
) -> dict[str, dict]:
    """Score each arm's pilot test predictions; Nimble-style arms skip focus."""
    records, _ = pilot_test_records(bench)
    metrics = json.loads((bench / "metrics.json").read_text())
    fixed_outputs = _fixed_outputs(bench)
    fixed = _check_fixed(records, fixed_outputs, metrics["test"]["fixed"])
    results = {}
    for arm, outputs in arms.items():
        score = _metrics(records, {**fixed_outputs, **outputs})
        if not with_focus:
            score.pop(QC)
        _pair_with_fixed(score, fixed)
        results[arm] = score
    return results


def _write(path: Path, bench: Path, scope: str, results: dict) -> None:
    metrics = json.loads((bench / "metrics.json").read_text())
    _json_write(
        path,
        {
            "scope": scope,
            "test_table_sha256": metrics["split_audit"]["tables"]["test"]["sha256"],
            "results": results,
        },
    )


def tabular(args: Any) -> None:  # noqa: ANN401
    """Predict the pilot test rows with the fitted TabDPT, RealMLP and TabM."""
    _, inputs = pilot_test_records(args.bench)
    outputs: dict[str, Outputs] = {}
    for family in ARMS:
        outputs[family] = {}
        for task, matrix in inputs.items():
            source = args.dest / f"models/foundation/{family}/{task}/estimator.pkl"
            with source.open("rb") as stream:
                model = pickle.load(stream)
            outputs[family][task] = np.asarray(
                model.predict_proba(_impute(matrix)), dtype=np.float64
            )
    results = score_arms(args.bench, outputs)
    _write(
        args.out,
        args.bench,
        "pilot test fields; arms fitted on the pilot training rows; no refit",
        results,
    )
    print(
        json.dumps(
            {arm: round(s[SEG]["chain_mean_f1"], 4) for arm, s in results.items()}
        )
    )


def nimble(args: Any) -> None:  # noqa: ANN401
    """Fold Nimble's choice probabilities into the pilot algorithm step."""
    records, _ = pilot_test_records(args.bench)
    answers = json.loads(args.answers.read_text())
    count = sum(1 for row in records if row["utilities"])
    folded = algorithm_probabilities(answers["requests"], count)
    results = score_arms(
        args.bench, {args.arm: {"algorithm_selection": folded}}, with_focus=False
    )
    _write(
        args.out,
        args.bench,
        (
            "pilot test fields; Bespoke-Nimble-9B-v3 chooses the algorithm; "
            "parameters come from the fixed recipe; no focus step"
        ),
        results,
    )
    print(json.dumps({args.arm: round(results[args.arm][SEG]["chain_mean_f1"], 4)}))


def stored(args: Any) -> None:  # noqa: ANN401
    """Score predictions that were saved earlier on the pilot test fields."""
    outputs: dict[str, Outputs] = {}
    for arm, path in args.predictions:
        with np.load(path, allow_pickle=False) as data:
            outputs[arm] = {task: data[task] for task in TASKS}
    results = score_arms(args.bench, outputs)
    _write(
        args.out,
        args.bench,
        (
            "pilot test fields; predictions saved earlier by their own runs; "
            "no refit; the test fields were exposed before, so diagnostic only"
        ),
        results,
    )
    print(
        json.dumps(
            {arm: round(s[SEG]["chain_mean_f1"], 4) for arm, s in results.items()}
        )
    )


def export(args: Any) -> None:  # noqa: ANN401
    """Write the pilot test inputs in the layout the Nimble client reads."""
    _, inputs = pilot_test_records(args.bench)
    args.out.mkdir(parents=True)
    with (args.out / "inputs.npz").open("xb") as stream:
        np.savez_compressed(
            stream,
            image_qc=inputs["image_qc"],
            algorithm_selection=inputs["algorithm_selection"],
            parameter_configuration=inputs["parameter_configuration"],
        )
    print({task: matrix.shape for task, matrix in inputs.items()})


def main() -> None:
    """Run one stage from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    for name in ("export", "tabular", "nimble", "stored"):
        stage = sub.add_parser(name)
        stage.add_argument("bench", type=Path)
        stage.add_argument("out", type=Path)
        if name == "tabular":
            stage.add_argument("--dest", type=Path, required=True)
        if name == "nimble":
            stage.add_argument("answers", type=Path)
            stage.add_argument("--arm", required=True)
        if name == "stored":
            stage.add_argument(
                "--predictions",
                nargs=2,
                action="append",
                metavar=("ARM", "NPZ"),
                type=str,
                required=True,
            )
    args = parser.parse_args()
    if args.stage == "stored":
        args.predictions = [(arm, Path(path)) for arm, path in args.predictions]
    {"export": export, "tabular": tabular, "nimble": nimble, "stored": stored}[
        args.stage
    ](args)


if __name__ == "__main__":
    main()
