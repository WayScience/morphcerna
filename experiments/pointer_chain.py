"""Fit configuration corrections for the algorithm the frozen pointer runs."""

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from experiments.pointer_residual import (
    MATRIX_DIMENSIONS,
    MIN_GAIN,
    PENALTIES,
    Correction,
    _inputs,
    _prior,
    _validate,
    _write_json,
    choose,
    fit_correction,
    predict_correction,
)
from experiments.pointer_tuning import (
    UTILITY_TEMPERATURE,
    _check_development,
    _rows,
    targets,
    utilities,
)
from experiments.transfer import (
    TASKS,
    _read_probabilities,
    _validate_predictions,
    score_predictions,
    verify_predictions,
)
from experiments.verify_comparison import _paired
from morphcerna.datasets import sha256
from morphcerna.evaluation import segmentation_metrics
from morphcerna.experiment import ALGORITHMS, Record

ALGORITHM, SETTINGS = TASKS
ARMS = ("routed-chain", "pooled-chain")
N_ALGORITHMS = len(ALGORITHMS)


def selected_rows(policy: NDArray) -> NDArray:
    """Map algorithm choices to flat, field-major configuration row indices."""
    if (
        policy.ndim != MATRIX_DIMENSIONS
        or policy.shape[1] != N_ALGORITHMS
        or not len(policy)
        or not np.isfinite(policy).all()
        or (policy < 0).any()
        or not np.allclose(policy.sum(axis=1), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError("invalid algorithm probabilities")
    return np.arange(len(policy)) * N_ALGORITHMS + policy.argmax(axis=1)


def _check_settings(x: NDArray, prior: NDArray) -> None:
    _validate(x, prior)
    if not np.array_equal(
        x[:, -1], np.tile(np.arange(N_ALGORITHMS), len(x) // N_ALGORITHMS)
    ):
        raise ValueError("configuration rows must follow field-major algorithm order")


def fit_settings(
    x: NDArray, prior: NDArray, target: NDArray, policy: NDArray, *, penalty: float
) -> list[Correction | None]:
    """Fit one model per algorithm, using only rows routed to that algorithm."""
    _check_settings(x, prior)
    selected = selected_rows(policy)
    if len(x) != N_ALGORITHMS * len(policy) or target.shape != prior.shape:
        raise ValueError("configuration targets or policy do not align with features")
    models: list[Correction | None] = []
    for index in range(N_ALGORITHMS):
        take = selected[selected % N_ALGORITHMS == index]
        models.append(
            fit_correction(x[take], prior[take], target[take], penalty=penalty)
            if len(take)
            else None
        )
    return models


def predict_settings(
    models: list[Correction | None], x: NDArray, prior: NDArray
) -> NDArray:
    """Apply branch weights, keeping the prior for unsupported algorithms."""
    _check_settings(x, prior)
    if len(models) != N_ALGORITHMS:
        raise ValueError("wrong number of algorithm branches")
    result = prior.astype(np.float64, copy=True)
    for index, model in enumerate(models):
        if model is not None:
            take = slice(index, None, N_ALGORITHMS)
            result[take] = predict_correction(model, x[take], prior[take])
    return result


def _segmentation(rows: list[Record]) -> list[Record]:
    return [r for r in rows if r["utilities"]]


def _fit(benchmark: Path, priors: Path, path: Path) -> None:
    splits = ("train", "validation")
    train, val = (_rows(benchmark / f"{s}.jsonl", s) for s in splits)
    _check_development(train, val)
    x, xv = (
        _inputs(rows, s, benchmark / f"kev-input-{s}.npz")[SETTINGS]
        for s, rows in zip(splits, (train, val), strict=True)
    )
    p, pv = (_prior(priors / f"{s}.npz") for s in splits)
    for rows, prior in ((train, p), (val, pv)):
        _validate_predictions(
            {task: prior[task] for task in TASKS}, len(_segmentation(rows))
        )
    target = targets(
        utilities(train, SETTINGS, "train"), temperature=UTILITY_TEMPERATURE
    )
    reference = segmentation_metrics(_segmentation(val), pv[ALGORITHM], pv[SETTINGS])
    trials = {}
    for arm in ARMS:
        trials[arm] = _fit_arm(arm, x, p, target)
    baseline = reference["chain_mean_f1"]
    scores = {}
    for arm, variants in trials.items():
        scores[arm] = {
            penalty: segmentation_metrics(
                _segmentation(val), pv[ALGORITHM], _predict(model, xv, pv[SETTINGS])
            )["chain_mean_f1"]
            for penalty, model in variants.items()
        }
    selected = {arm: choose(baseline, scores[arm]) for arm in ARMS}
    _write_json(
        path,
        {
            "algorithm_order": list(ALGORITHMS),
            "validation_baseline": baseline,
            "training_routed_rows": np.bincount(
                selected_rows(p[ALGORITHM]) % N_ALGORITHMS, minlength=N_ALGORITHMS
            ).tolist(),
            "selected": selected,
            "validation_chain_f1": scores,
            "trials": trials,
            "minimum_validation_gain": MIN_GAIN,
            "inputs_sha256": {
                file.name: sha256(file)
                for s in splits
                for file in (
                    benchmark / f"{s}.jsonl",
                    benchmark / f"kev-input-{s}.npz",
                    priors / f"{s}.npz",
                )
            },
        },
    )


def _fit_arm(arm: str, x: NDArray, p: dict, target: NDArray) -> dict:
    if arm == "routed-chain":
        return {
            k: fit_settings(x, p[SETTINGS], target, p[ALGORITHM], penalty=k)
            for k in PENALTIES
        }
    return {k: fit_correction(x, p[SETTINGS], target, penalty=k) for k in PENALTIES}


def _predict(
    model: Correction | list[Correction | None], x: NDArray, p: NDArray
) -> NDArray:
    if isinstance(model, list):
        return predict_settings(model, x, p)
    return predict_correction(model, x, p)


def _freeze(args: argparse.Namespace) -> None:
    artifact = json.loads(args.artifact.read_text())
    if artifact["algorithm_order"] != list(ALGORITHMS):
        raise ValueError("algorithm order differs from fit")
    p = _read_probabilities(args.prior)
    _validate_predictions({task: p[task] for task in TASKS}, len(p[ALGORITHM]))
    x = _read_probabilities(args.inputs)[SETTINGS]
    _check_settings(x, p[SETTINGS])
    args.output.mkdir()
    for arm in ARMS:
        penalty = artifact["selected"][arm]
        scores = (
            p[SETTINGS]
            if penalty is None
            else _predict(artifact["trials"][arm][str(penalty)], x, p[SETTINGS])
        )
        with (args.output / f"{arm}.npz").open("xb") as out:
            np.savez_compressed(
                out, algorithm_selection=p[ALGORITHM], parameter_configuration=scores
            )
    _write_json(
        args.output / "receipt.json",
        {
            "artifact_sha256": sha256(args.artifact),
            "inputs_sha256": sha256(args.inputs),
            "prior_sha256": sha256(args.prior),
            "predictions": {arm: sha256(args.output / f"{arm}.npz") for arm in ARMS},
        },
    )


def _reference_rows(args: argparse.Namespace) -> list[Record]:
    if args.scope == "external-diagnostic":
        rows = json.loads(args.reference.read_text())
        panel = json.loads(args.panel.read_text())
        keys = ("image_id", "group")
        if [[r[k] for k in keys] for r in rows] != [
            [r[k] for k in keys] for r in panel["fields"]
        ]:
            raise ValueError("panel and reference rows differ")
        if panel["input_sha256"] != sha256(args.inputs):
            raise ValueError("panel and inputs differ")
    else:
        rows = _rows(args.reference, args.scope)
        _inputs(rows, args.scope, args.inputs)
        rows = _segmentation(rows)
    return rows


def _score(args: argparse.Namespace) -> None:
    rows = _reference_rows(args)
    receipt = json.loads((args.output / "receipt.json").read_text())
    for key in ("artifact", "inputs", "prior"):
        if sha256(getattr(args, key)) != receipt[f"{key}_sha256"]:
            raise ValueError(f"{key} differs from frozen prediction receipt")
    paths = {arm: args.output / f"{arm}.npz" for arm in ARMS}
    outputs = verify_predictions(paths, receipt["predictions"])
    for arm, path in [("original", args.prior), *args.baseline]:
        if arm in outputs:
            raise ValueError(f"duplicate prediction arm: {arm}")
        p = _read_probabilities(Path(path))
        outputs[arm] = {task: p[task] for task in TASKS}
    for arm in ARMS:
        np.testing.assert_array_equal(
            outputs[arm][ALGORITHM], outputs["original"][ALGORITHM]
        )
    scores = score_predictions(rows, outputs)
    if args.scope == "validation":
        _verify_selection(args, scores)
    paired = {}
    for arm in ARMS:
        metric = scores[arm].copy()
        paired[arm] = _paired(metric, scores["original"]) | {
            "delta": metric["paired_delta_vs_fixed"],
            "ci95": metric["paired_delta_ci95_grouped"],
        }
    _write_json(
        args.output / "metrics.json",
        {
            "scope": args.scope,
            "reference_sha256": sha256(args.reference),
            "results": scores,
            "paired_vs_original": paired,
        },
    )


def _verify_selection(args: argparse.Namespace, scores: dict) -> None:
    artifact = json.loads(args.artifact.read_text())
    for path in (args.inputs, args.prior, args.reference):
        if sha256(path) != artifact["inputs_sha256"][path.name]:
            raise ValueError("validation file differs from fit receipt")
    for arm, penalty in artifact["selected"].items():
        target = (
            artifact["validation_baseline"]
            if penalty is None
            else artifact["validation_chain_f1"][arm][str(penalty)]
        )
        np.testing.assert_equal(scores[arm]["chain_mean_f1"], target)


def main() -> None:
    """Fit on development, freeze predictions, or score using separate labels."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    fit = commands.add_parser("fit")
    for name in ("benchmark", "priors", "output"):
        fit.add_argument(name, type=Path)
    freeze = commands.add_parser("freeze")
    score = commands.add_parser("score")
    for command in (freeze, score):
        for name in ("artifact", "inputs", "prior", "output"):
            command.add_argument(name, type=Path)
    score.add_argument("reference", type=Path)
    score.add_argument(
        "--scope", choices=("validation", "test", "external-diagnostic"), required=True
    )
    score.add_argument("--panel", type=Path)
    score.add_argument("--baseline", action="append", nargs=2, default=[])
    args = parser.parse_args()
    if args.stage == "fit":
        _fit(args.benchmark, args.priors, args.output)
    elif args.stage == "freeze":
        _freeze(args)
    else:
        if args.scope == "external-diagnostic" and args.panel is None:
            parser.error("external scores require --panel")
        _score(args)


if __name__ == "__main__":
    main()
