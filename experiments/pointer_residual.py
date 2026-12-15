"""Fit a regularized, task-specific correction to frozen Kev probabilities."""

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from experiments.pointer_tuning import (
    TASKS,
    UTILITY_TEMPERATURE,
    _check_development,
    _rows,
    _scores,
    targets,
    utilities,
)
from morphcerna.datasets import sha256
from morphcerna.experiment import Record, training_arrays

PENALTIES = (0.01, 0.1, 1.0)
MIN_GAIN = 0.005
ARMS = ("residual", "tabular-linear")
MATRIX_DIMENSIONS = 2


class Correction(TypedDict):
    """Portable fitted state, with no training data or upstream weights."""

    center: list[float]
    scale: list[float]
    weights: list[list[float]]
    use_prior: bool


def _validate(x: NDArray, prior: NDArray) -> None:
    if x.ndim != MATRIX_DIMENSIONS or not x.size or np.isinf(x).any():
        raise ValueError("expected features with finite values or NaN")
    if (
        prior.ndim != MATRIX_DIMENSIONS
        or len(prior) != len(x)
        or not prior.size
        or not np.isfinite(prior).all()
        or (prior < 0).any()
        or not np.allclose(prior.sum(axis=1), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError("expected aligned class probabilities")


def _design(x: NDArray, center: NDArray, scale: NDArray) -> NDArray:
    standardized = (np.where(np.isnan(x), center, x) - center) / scale
    return np.column_stack((np.ones(len(x)), standardized))


def _offset(prior: NDArray, *, use_prior: bool) -> NDArray:
    if not use_prior:
        return np.zeros(prior.shape)
    return np.log(np.maximum(prior.astype(np.float64), 1e-12))


def _row_mass(x: NDArray, row_weights: NDArray | None) -> NDArray:
    mass = (
        np.ones(len(x)) if row_weights is None else np.asarray(row_weights, dtype=float)
    )
    if mass.shape != (len(x),) or not np.isfinite(mass).all() or (mass <= 0).any():
        raise ValueError("row weights must be finite, positive and aligned")
    return mass


def fit_correction(  # noqa: PLR0913
    x: NDArray,
    prior: NDArray,
    target: NDArray,
    *,
    penalty: float,
    use_prior: bool = True,
    row_weights: NDArray | None = None,
) -> Correction:
    """Fit soft-label cross entropy with an L2 penalty on the additive weights."""
    _validate(x, prior)
    if target.shape != prior.shape:
        raise ValueError("target shape differs from prior probabilities")
    _validate(x, target)
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("penalty must be finite and positive")
    mass = _row_mass(x, row_weights)
    weights = mass[:, None]
    count = (np.isfinite(x) * weights).sum(axis=0)
    count = np.where(count > 0, count, 1.0)
    center = np.nansum(x * weights, axis=0) / count
    centered = np.where(np.isnan(x), 0.0, x - center)
    scale = np.sqrt((np.square(centered) * weights).sum(axis=0) / count)
    scale = np.where(scale > 0, scale, 1.0)
    design = _design(x, center, scale)
    offset = _offset(prior, use_prior=use_prior)
    shape = (design.shape[1], prior.shape[1])
    total = mass.sum()

    def objective(flat: NDArray) -> tuple[float, NDArray]:
        weights = flat.reshape(shape)
        logits = offset + design @ weights
        log_p = logits - logsumexp(logits, axis=1, keepdims=True)
        loss = -(target * log_p * mass[:, None]).sum() / total
        loss += penalty * np.square(flat).sum() / 2
        grad = design.T @ ((np.exp(log_p) - target) * mass[:, None]) / total
        grad += penalty * weights
        return float(loss), grad.ravel()

    result = minimize(
        objective,
        np.zeros(np.prod(shape)),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 300},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f"correction fit failed: {result.message}")
    return Correction(
        center=center.tolist(),
        scale=scale.tolist(),
        weights=result.x.reshape(shape).tolist(),
        use_prior=use_prior,
    )


def predict_correction(model: Correction, x: NDArray, prior: NDArray) -> NDArray:
    """Apply the saved correction without fitting anything on these rows."""
    _validate(x, prior)
    center, scale, weights = (
        np.asarray(model[k]) for k in ("center", "scale", "weights")
    )
    if (
        center.shape != (x.shape[1],)
        or scale.shape != center.shape
        or weights.shape != (x.shape[1] + 1, prior.shape[1])
        or not all(np.isfinite(a).all() for a in (center, scale, weights))
        or (scale <= 0).any()
    ):
        raise ValueError("invalid fitted correction")
    logits = (
        _offset(prior, use_prior=model["use_prior"])
        + _design(x, center, scale) @ weights
    )
    return softmax(logits, axis=1)


def apply_frozen(
    models: dict[str, Correction | None],
    features: Mapping[str, NDArray],
    probabilities: Mapping[str, NDArray],
) -> dict[str, NDArray]:
    """Apply saved weights to the supplied tasks only; never fit on new inputs."""
    if (
        not features
        or features.keys() != probabilities.keys()
        or not features.keys() <= models.keys()
        or not features.keys() <= set(TASKS)
    ):
        raise ValueError("incompatible frozen inference task set")
    result = {}
    for task, x in features.items():
        p, model = probabilities[task], models[task]
        if model is None:
            _validate(x, p)
            result[task] = p
        else:
            result[task] = predict_correction(model, x, p)
    return result


def choose(original: float, candidates: dict[float, float]) -> float | None:
    """Require a practical validation gain and prefer stronger shrinkage on ties."""
    best = max(candidates, key=lambda p: (candidates[p], p))
    return best if candidates[best] - original >= MIN_GAIN else None


def _inputs(rows: list[Record], split: str, inputs: Path) -> dict[str, NDArray]:
    with np.load(inputs, allow_pickle=False) as bundle:
        result = {}
        for task in TASKS:
            x, y = training_arrays(rows, task, split)
            np.testing.assert_array_equal(x, bundle[task])
            if split != "test":
                np.testing.assert_array_equal(y, bundle[f"{task}_y"])
            result[task] = x
    return result


def _prior(path: Path) -> dict[str, NDArray]:
    with np.load(path, allow_pickle=False) as arrays:
        return {task: arrays[task] for task in TASKS}


def _components(scores: dict) -> dict[str, float]:
    seg = scores["segmentation"]
    return {
        "image_qc": scores["focus"]["macro_f1"],
        "algorithm_selection": seg["mean_oracle_f1"] - seg["algorithm_regret"],
        "parameter_configuration": seg["parameter_mean_f1"],
    }


def _fit(args: argparse.Namespace) -> None:
    train = _rows(args.benchmark / "train.jsonl", "train")
    val = _rows(args.benchmark / "validation.jsonl", "validation")
    _check_development(train, val)
    matrices = {
        split: _inputs(rows, split, args.benchmark / f"kev-input-{split}.npz")
        for split, rows in (("train", train), ("validation", val))
    }
    train_prior = _prior(args.prior / "train.npz")
    val_prior = _prior(args.prior / "validation.npz")
    original = _components(_scores(val, "validation", val_prior))
    models: dict[str, dict[str, Correction | None]] = {arm: {} for arm in ARMS}
    selection: dict[str, dict] = {arm: {} for arm in ARMS}
    for task in TASKS:
        soft = targets(
            utilities(train, task, "train"),
            temperature=None if task == "image_qc" else UTILITY_TEMPERATURE,
        )
        for arm in ARMS:
            fits = {
                penalty: fit_correction(
                    matrices["train"][task],
                    train_prior[task],
                    soft,
                    penalty=penalty,
                    use_prior=arm == "residual",
                )
                for penalty in PENALTIES
            }
            scores = {}
            for penalty, model in fits.items():
                corrected = predict_correction(
                    model, matrices["validation"][task], val_prior[task]
                )
                scores[penalty] = _components(
                    _scores(val, "validation", val_prior | {task: corrected})
                )[task]
            winner = (
                choose(original[task], scores)
                if arm == "residual"
                else max(PENALTIES, key=lambda p: (scores[p], p))
            )
            models[arm][task] = None if winner is None else fits[winner]
            selection[arm][task] = {"penalty": winner, "validation_scores": scores}
    receipt = {
        "models": models,
        "selection": selection,
        "min_gain": MIN_GAIN,
        "original_validation": original,
        "development_sha256": {
            path.name: sha256(path)
            for path in (
                args.benchmark / "train.jsonl",
                args.benchmark / "validation.jsonl",
                args.benchmark / "kev-input-train.npz",
                args.benchmark / "kev-input-validation.npz",
            )
        },
        "prior_sha256": {
            s: sha256(args.prior / f"{s}.npz") for s in ("train", "validation")
        },
    }
    _write_json(args.output, receipt)


def _write_json(path: Path, payload: dict) -> None:
    with path.open("x") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _verify_validation(args: argparse.Namespace, artifact: dict, scores: dict) -> None:
    if sha256(args.prior / "validation.npz") != artifact["prior_sha256"]["validation"]:
        raise ValueError("validation prior differs from fit receipt")
    for name in ("validation.jsonl", "kev-input-validation.npz"):
        if sha256(args.benchmark / name) != artifact["development_sha256"][name]:
            raise ValueError(f"validation input differs from fit receipt: {name}")
    np.testing.assert_equal(
        _components(scores["original"]), artifact["original_validation"]
    )
    for arm in ARMS:
        for task, value in _components(scores[arm]).items():
            trial = artifact["selection"][arm][task]
            penalty = trial["penalty"]
            expected = (
                artifact["original_validation"][task]
                if penalty is None
                else trial["validation_scores"][str(penalty)]
            )
            np.testing.assert_equal(value, expected)


def _compare(records: list[Record], outputs: dict, scores: dict) -> dict:
    from experiments.verify_comparison import _focus_paired, _paired

    paired = {}
    for arm in ARMS:
        paired[arm] = {}
        for baseline in ("original", "tabular-linear", "fixed", "catboost"):
            if baseline == arm:
                continue
            seg = scores[arm]["segmentation"].copy()
            pair = _paired(seg, scores[baseline]["segmentation"])
            paired[arm][baseline] = {
                "focus": _focus_paired(
                    records, outputs[arm]["image_qc"], outputs[baseline]["image_qc"]
                ),
                "chain": pair
                | {
                    "delta": seg["paired_delta_vs_fixed"],
                    "ci95": seg["paired_delta_ci95_grouped"],
                },
            }
    return paired


def _evaluate(args: argparse.Namespace) -> None:
    from experiments.verify_comparison import _probabilities

    split = args.split
    records = _rows(args.benchmark / f"{split}.jsonl", split)
    x = _inputs(records, split, args.benchmark / f"kev-input-{split}.npz")
    counts = {task: len(values) for task, values in x.items()}
    p = _probabilities(args.prior / f"{split}.npz", counts)
    artifact = json.loads(args.artifact.read_text())
    outputs = {"original": p}
    for arm in ARMS:
        outputs[arm] = apply_frozen(artifact["models"][arm], x, p)
    baselines = ("fixed", "lightgbm", "catboost", "tabpfn")
    outputs.update(
        {
            arm: _probabilities(
                args.benchmark / "predictions" / f"{arm}-{split}.npz", counts
            )
            for arm in baselines
        }
    )
    scores = {arm: _scores(records, split, probs) for arm, probs in outputs.items()}
    if split == "validation":
        _verify_validation(args, artifact, scores)
    args.output.mkdir()
    for arm in ARMS:
        with (args.output / f"{arm}.npz").open("xb") as stream:
            np.savez_compressed(
                stream,
                image_qc=outputs[arm]["image_qc"],
                algorithm_selection=outputs[arm]["algorithm_selection"],
                parameter_configuration=outputs[arm]["parameter_configuration"],
            )
    _write_json(
        args.output / "metrics.json",
        {
            "scope": "selection"
            if split == "validation"
            else "previously exposed test; diagnostic only",
            "scores": scores,
            "paired": _compare(records, outputs, scores),
            "artifact_sha256": sha256(args.artifact),
        },
    )


def main() -> None:
    """Fit on development inputs or evaluate a saved, unchanged correction."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    fit, evaluate = (commands.add_parser(name) for name in ("fit", "evaluate"))
    for command in (fit, evaluate):
        for name in ("benchmark", "prior", "output"):
            command.add_argument(f"--{name}", type=Path, required=True)
    evaluate.add_argument("--artifact", type=Path, required=True)
    evaluate.add_argument("--split", choices=("validation", "test"), required=True)
    args = parser.parse_args()
    (_fit if args.stage == "fit" else _evaluate)(args)


if __name__ == "__main__":
    main()
