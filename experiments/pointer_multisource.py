"""Test configuration corrections with an additional acquisition source."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from experiments.pointer_chain import ALGORITHM, SETTINGS, _check_settings
from experiments.pointer_residual import (
    _write_json,
    fit_correction,
    predict_correction,
)
from experiments.pointer_tuning import UTILITY_TEMPERATURE, targets
from experiments.transfer import TASKS, _read_probabilities, _validate_predictions
from experiments.verify_comparison import _paired
from morphcerna.datasets import sha256
from morphcerna.experiment import ALGORITHMS, Record, training_arrays

PENALTY = 0.1


@dataclass(frozen=True)
class Cohort:
    """Aligned segmentation features and frozen probabilities from one source."""

    rows: list[Record]
    x: NDArray
    prior: dict[str, NDArray]
    hashes: dict[str, str]

    @property
    def dataset(self) -> str:
        """Return the single verified dataset identifier."""
        return self.rows[0]["dataset"]


def _load(paths: tuple[Path, Path, Path], *, pilot: bool = False) -> Cohort:
    reference, inputs, prior_file = paths
    text = reference.read_text()
    records = (
        [json.loads(line) for line in text.splitlines()] if pilot else json.loads(text)
    )
    rows = [r for r in records if r["utilities"]]
    split = "train" if pilot else "test"
    if (
        not rows
        or {r["split"] for r in rows} != {split}
        or len({r["dataset"] for r in rows}) != 1
        or len({r["image_id"] for r in rows}) != len(rows)
    ):
        raise ValueError("expected one source with unique segmentation fields")
    matrices = _read_probabilities(inputs)
    for task in TASKS:
        x, _ = training_arrays(rows, task, split)
        np.testing.assert_array_equal(x, matrices[task])
    p = _read_probabilities(prior_file)
    prior = {task: p[task] for task in TASKS}
    _validate_predictions(prior, len(rows))
    _check_settings(matrices[SETTINGS], prior[SETTINGS])
    return Cohort(
        rows,
        matrices[SETTINGS],
        prior,
        {
            key: sha256(path)
            for key, path in zip(("labels", "inputs", "prior"), paths, strict=True)
        },
    )


def _targets(cohort: Cohort) -> NDArray:
    u = np.asarray([r["utilities"][a] for r in cohort.rows for a in ALGORITHMS])
    return targets(u, temperature=UTILITY_TEMPERATURE)


def _fit(pilot: Cohort, extra: Cohort, output: Path) -> None:
    if pilot.dataset == extra.dataset:
        raise ValueError("training sources must differ")
    sources = (pilot, extra)
    x, p, y = (
        np.concatenate(values)
        for values in (
            [c.x for c in sources],
            [c.prior[SETTINGS] for c in sources],
            [_targets(c) for c in sources],
        )
    )
    mass = np.concatenate([np.full(len(c.x), 1 / len(c.x)) for c in sources])
    models = {
        "pilot-only": fit_correction(
            pilot.x, pilot.prior[SETTINGS], _targets(pilot), penalty=PENALTY
        ),
        "multi-kev": fit_correction(x, p, y, penalty=PENALTY, row_weights=mass),
        "multi-linear": fit_correction(
            x, p, y, penalty=PENALTY, row_weights=mass, use_prior=False
        ),
    }
    _write_json(
        output,
        {
            "penalty": PENALTY,
            "utility_temperature": UTILITY_TEMPERATURE,
            "algorithm_order": list(ALGORITHMS),
            "models": models,
            "training": {
                c.dataset: {"fields": len(c.rows), "sha256": c.hashes} for c in sources
            },
        },
    )


def _freeze(args: argparse.Namespace) -> None:
    model = json.loads(args.artifact.read_text())
    panel = json.loads(args.panel.read_text())
    if args.dataset in model["training"] or model["algorithm_order"] != list(
        ALGORITHMS
    ):
        raise ValueError(
            "evaluation source overlaps training or algorithm order differs"
        )
    paths = {
        key: sha256(getattr(args, key))
        for key in ("artifact", "panel", "inputs", "prior")
    }
    if paths["inputs"] != panel["input_sha256"]:
        raise ValueError("evaluation inputs differ from panel")
    x = _read_probabilities(args.inputs)[SETTINGS]
    p = _read_probabilities(args.prior)
    _validate_predictions(p, len(panel["fields"]))
    _check_settings(x, p[SETTINGS])
    args.output.mkdir()
    for arm, weights in model["models"].items():
        scores = predict_correction(weights, x, p[SETTINGS])
        with (args.output / f"{arm}.npz").open("xb") as stream:
            np.savez_compressed(
                stream, algorithm_selection=p[ALGORITHM], parameter_configuration=scores
            )
    _write_json(
        args.output / "predictions.json",
        {
            "dataset": args.dataset,
            "sha256": paths,
            "predictions": {
                arm: sha256(args.output / f"{arm}.npz") for arm in model["models"]
            },
        },
    )


def _score(args: argparse.Namespace) -> None:
    from experiments.transfer import score_predictions, verify_predictions

    frozen = json.loads((args.output / "predictions.json").read_text())
    for key, digest in frozen["sha256"].items():
        if sha256(getattr(args, key)) != digest:
            raise ValueError(f"{key} differs from frozen receipt")
    cohort = _load((args.labels, args.inputs, args.prior))
    fields = json.loads(args.panel.read_text())["fields"]
    if cohort.dataset != frozen["dataset"] or [
        (r["image_id"], r["group"]) for r in cohort.rows
    ] != [(r["image_id"], r["group"]) for r in fields]:
        raise ValueError("evaluation source or field order differs")
    hashes = frozen["predictions"]
    outputs = verify_predictions({a: args.output / f"{a}.npz" for a in hashes}, hashes)
    outputs["original"] = cohort.prior
    for baseline in ("fixed", "lightgbm", "catboost"):
        outputs[baseline] = _read_probabilities(args.baselines / f"{baseline}.npz")
    results = score_predictions(cohort.rows, outputs)
    pairs = {}
    for baseline in ("original", "pilot-only", "multi-linear"):
        metric = results["multi-kev"].copy()
        pairs[baseline] = _paired(metric, results[baseline]) | {
            "delta": metric["paired_delta_vs_fixed"],
            "ci95": metric["paired_delta_ci95_grouped"],
        }
    _write_json(
        args.output / "metrics.json",
        {
            "scope": "source excluded from fitting; previously inspected",
            "dataset": cohort.dataset,
            "labels_sha256": cohort.hashes["labels"],
            "groups": Counter(r["group"] for r in cohort.rows),
            "results": results,
            "multi_kev_paired": pairs,
        },
    )


def main() -> None:
    """Fit a two-source model and score separately frozen transfer predictions."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    fit = sub.add_parser("fit")
    for source in ("pilot", "extra"):
        fit.add_argument(f"--{source}", type=Path, nargs=3, required=True)
    fit.add_argument("output", type=Path)
    freeze, score = (sub.add_parser(stage) for stage in ("freeze", "score"))
    for command in (freeze, score):
        for name in ("artifact", "panel", "inputs", "prior", "output"):
            command.add_argument(name, type=Path)
    freeze.add_argument("--dataset", required=True)
    score.add_argument("labels", type=Path)
    score.add_argument("baselines", type=Path)
    args = parser.parse_args()
    if args.stage == "fit":
        _fit(
            _load(tuple(args.pilot), pilot=True), _load(tuple(args.extra)), args.output
        )
    elif args.stage == "freeze":
        _freeze(args)
    else:
        _score(args)


if __name__ == "__main__":
    main()
