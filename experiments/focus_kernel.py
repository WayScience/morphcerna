"""Fit a nonlinear focus probe on frozen Kev states, with a matched control."""

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cdist
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from experiments.focus_adaptation import MODALITIES, _source, balance, video_folds
from experiments.focus_transfer import TASK, _focus_probabilities, _inputs
from experiments.pointer_residual import _write_json
from experiments.pointer_tuning import _cached
from experiments.transfer import _read_probabilities
from morphcerna.datasets import sha256
from morphcerna.evaluation import qc_metrics

ARMS = ("measurements-kernel", "kev-state-kernel", "combined-kernel")
KERNEL_C = 10.0
STATE_DIMENSIONS = 3


def _transform(x: NDArray, center: NDArray, scale: NDArray) -> NDArray:
    if x.ndim != 2 or x.shape[1] != len(center) or np.isinf(x).any():  # noqa: PLR2004
        raise ValueError("feature block width or values differ")
    return (np.where(np.isnan(x), center, x) - center) / scale


def _kernel(query: list[NDArray], train: list[NDArray], gamma: list[float]) -> NDArray:
    if not query or len(query) != len(train) or len(query) != len(gamma):
        raise ValueError("incompatible feature blocks")
    return np.mean(
        [
            np.exp(-g * cdist(x, t, "sqeuclidean"))
            for x, t, g in zip(query, train, gamma, strict=True)
        ],
        axis=0,
    )


def fit_probe(blocks: list[NDArray], y: NDArray, mass: NDArray) -> dict:
    """Fit a regularized binary readout of similarities to training rows."""
    if not blocks or any(len(b) != len(y) for b in blocks) or set(y.tolist()) != {0, 1}:
        raise ValueError("training blocks need aligned rows and both focus classes")
    if mass.shape != y.shape or not np.isfinite(mass).all() or (mass <= 0).any():
        raise ValueError("training weights must be finite, positive and aligned")
    train, centers, scales, gamma = [], [], [], []
    for x in blocks:
        count = np.maximum(np.isfinite(x).sum(axis=0), 1)
        center = np.nansum(x, axis=0) / count
        centered = np.where(np.isnan(x), 0, x - center)
        scale = np.sqrt(np.square(centered).sum(axis=0) / count)
        scale = np.where(scale > 0, scale, 1)
        z = _transform(x, center, scale)
        distances = cdist(z, z, "sqeuclidean")
        nonzero = distances[distances > 0]
        gamma.append(1.0 / float(np.median(nonzero)) if nonzero.size else 1.0)
        train.append(z)
        centers.append(center.tolist())
        scales.append(scale.tolist())
    kernel = _kernel(train, train, gamma)
    model = LogisticRegression(C=KERNEL_C, solver="lbfgs", max_iter=1000)
    model.fit(kernel, y, sample_weight=mass * (len(y) / mass.sum()))
    return {
        "centers": centers,
        "scales": scales,
        "train": [x.tolist() for x in train],
        "gamma": gamma,
        "coef": model.coef_[0].tolist(),
        "intercept": float(np.asarray(model.intercept_).item()),
    }


def predict_probe(model: dict, blocks: list[NDArray]) -> NDArray:
    """Score saved fit without using other query rows or their labels."""
    if len(blocks) != len(model["train"]):
        raise ValueError("incompatible feature blocks")
    query = [
        _transform(x, np.asarray(center), np.asarray(scale))
        for x, center, scale in zip(
            blocks, model["centers"], model["scales"], strict=True
        )
    ]
    kernel = _kernel(query, [np.asarray(t) for t in model["train"]], model["gamma"])
    positive = expit(kernel @ np.asarray(model["coef"]) + model["intercept"])
    return np.column_stack((1 - positive, positive))


def _states(cache: Path, inputs: Path, count: int) -> NDArray:
    states = _cached(cache, inputs)[TASK]
    if (
        states.ndim != STATE_DIMENSIONS
        or states.shape[:2] != (count, 3)
        or not np.isfinite(states).all()
    ):
        raise ValueError("expected aligned decision and two option states")
    return states.reshape(count, -1).astype(np.float64)


def _blocks(arm: str, x: NDArray, states: NDArray) -> list[NDArray]:
    if arm == ARMS[0]:
        return [x]
    return [states] if arm == ARMS[1] else [x, states]


def _fit(args: argparse.Namespace) -> None:
    x, y, modes, groups, _ = _source(args.panel, args.data)
    h = _states(args.panel / "pointer-cache.npz", args.panel / "inputs.npz", len(x))
    pilot = _read_probabilities(args.pilot_inputs)
    xp, yp = pilot[TASK], pilot[f"{TASK}_y"]
    hp = _states(args.pilot_cache, args.pilot_inputs, len(xp))
    args.output.mkdir()
    for number, (video, held) in enumerate(video_folds(groups).items()):
        train = ~held & (y >= 0)
        if set(modes[train]) != set(MODALITIES):
            raise ValueError("training requires both Arcadia modalities")
        f, s = np.r_[xp, x[train]], np.r_[hp, h[train]]
        labels = np.r_[yp, y[train]]
        mass = np.r_[
            np.full(len(xp), 1 / len(xp)), balance(modes[train], groups[train])
        ]
        folder = args.output / str(number)
        folder.mkdir()
        for arm in ARMS:
            _write_json(
                folder / f"{arm}.json", fit_probe(_blocks(arm, f, s), labels, mass)
            )
        _write_json(
            folder / "fold.json",
            {
                "video": video,
                "training": (np.flatnonzero(train) + 1).tolist(),
                "held": (np.flatnonzero(held) + 1).tolist(),
            },
        )
    _write_json(
        args.output / "receipt.json",
        {
            "panel_sha256": sha256(args.panel / "panel.json"),
            "cache_sha256": sha256(args.panel / "pointer-cache.npz"),
            "pilot_inputs_sha256": sha256(args.pilot_inputs),
            "pilot_cache_sha256": sha256(args.pilot_cache),
            "kernel_c": KERNEL_C,
        },
    )


def _predict(args: argparse.Namespace) -> dict:
    manifest, x = _inputs(args.panel)
    receipt = json.loads((args.models / "receipt.json").read_text())
    if (
        sha256(args.panel / "panel.json") != receipt["panel_sha256"]
        or sha256(args.panel / "pointer-cache.npz") != receipt["cache_sha256"]
    ):
        raise ValueError("focus inputs differ from the fit receipt")
    groups = np.array([r["video"] for r in manifest["frames"]])
    h = _states(args.panel / "pointer-cache.npz", args.panel / "inputs.npz", len(x))
    output = {arm: np.empty((len(x), 2)) for arm in ARMS}
    for number, (video, held) in enumerate(video_folds(groups).items()):
        folder = args.models / str(number)
        fold = json.loads((folder / "fold.json").read_text())
        if (
            fold["video"] != video
            or fold["held"] != (np.flatnonzero(held) + 1).tolist()
            or set(fold["held"]) & set(fold["training"])
        ):
            raise ValueError("invalid acquisition fold")
        for arm in ARMS:
            model = json.loads((folder / f"{arm}.json").read_text())
            output[arm][held] = predict_probe(model, _blocks(arm, x[held], h[held]))
    return output


def _evaluate(args: argparse.Namespace) -> None:
    p = _predict(args)
    _, y, modes, videos, frozen = _source(args.panel, args.data)
    outputs = frozen | p
    for arm in ("mixed-kev", "mixed-linear", "mixed-catboost"):
        outputs[arm] = _focus_probabilities(args.controls / f"{arm}.npz", len(y))[TASK]
    masks = {"overall": y >= 0} | {m: (modes == m) & (y >= 0) for m in MODALITIES}
    masks.update({g: mask & (y >= 0) for g, mask in video_folds(videos).items()})
    args.output.mkdir()
    for arm, scores in p.items():
        with (args.output / f"{arm}.npz").open("xb") as stream:
            np.savez_compressed(stream, image_qc=scores)
    _write_json(
        args.output / "metrics.json",
        {
            "scope": "previously inspected Arcadia; leave-one-video-out diagnostic",
            "scores": {
                s: {
                    arm: qc_metrics(y[keep], scores[keep])
                    for arm, scores in outputs.items()
                }
                for s, keep in masks.items()
            },
        },
    )


def main() -> None:
    """Fit and reload a nonlinear focus probe without changing the backbone."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    fit, score = (sub.add_parser(s) for s in ("fit", "evaluate"))
    for command in (fit, score):
        for name in ("panel", "data", "output"):
            command.add_argument(name, type=Path)
    for name in ("pilot_inputs", "pilot_cache"):
        fit.add_argument(name, type=Path)
    for name in ("models", "controls"):
        score.add_argument(name, type=Path)
    args = parser.parse_args()
    (_fit if args.stage == "fit" else _evaluate)(args)


if __name__ == "__main__":
    main()
