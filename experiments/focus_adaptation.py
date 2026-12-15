"""Fit focus corrections across modalities, holding out one complete video."""

import argparse
import json
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier
from numpy.typing import NDArray

from experiments.focus_transfer import (
    FILES,
    PREDICTIONS,
    TASK,
    _focus_probabilities,
    _inputs,
    _rater,
    consensus,
)
from experiments.pointer_residual import _write_json, fit_correction, predict_correction
from experiments.transfer import _read_probabilities, verify_predictions
from morphcerna.datasets import sha256
from morphcerna.evaluation import qc_metrics

PENALTY = 0.1
MODALITIES = ("brightfield", "DIC")
LEARNED = ("mixed-kev", "mixed-linear", "mixed-catboost")


def video_folds(groups: NDArray) -> dict[str, NDArray]:
    """Hold out every frame from each video exactly once."""
    videos = sorted(set(groups.tolist()))
    if len(videos) < 2:  # noqa: PLR2004
        raise ValueError("need at least two videos")
    return {video: groups == video for video in videos}


def balance(modes: NDArray, videos: NDArray) -> NDArray:
    """Give modalities equal weight and videos equal weight within each modality."""
    if not len(modes) or modes.shape != videos.shape:
        raise ValueError("video and modality rows must align")
    if any(len(set(modes[videos == v])) != 1 for v in set(videos)):
        raise ValueError("each video must belong to one modality")
    result = np.empty(len(modes))
    for mode in sorted(set(modes)):
        member = modes == mode
        groups = sorted(set(videos[member]))
        for group in groups:
            mask = member & (videos == group)
            result[mask] = 1 / (len(groups) * int(mask.sum()))
    return result / len(set(modes))


def _source(panel: Path, data: Path) -> tuple:
    manifest, x = _inputs(panel)
    receipt = json.loads((panel / "predictions.json").read_text())
    if sha256(panel / "panel.json") != receipt["panel_sha256"]:
        raise ValueError("panel manifest differs from the frozen receipt")
    outputs = verify_predictions(
        {arm: panel / f"{arm}.npz" for arm in PREDICTIONS}, receipt["predictions"]
    )
    frames = manifest["frames"]
    if [r["frame"] for r in frames] != list(range(1, len(x) + 1)):
        raise ValueError("frame order differs from the feature matrix")
    modes = np.array([r["modality"] for r in frames])
    videos = np.array([r["video"] for r in frames])
    labels = consensus([_rater(data / n) for n in FILES if n.endswith(".csv")], len(x))
    return x, labels, modes, videos, {arm: v[TASK] for arm, v in outputs.items()}


def _fit_fold(x: NDArray, p: NDArray, y: NDArray, mass: NDArray, out: Path) -> None:
    if set(y.tolist()) != {0, 1}:
        raise ValueError("focus training requires both classes")
    for arm in LEARNED[:2]:
        model = fit_correction(
            x,
            p,
            np.eye(2)[y],
            penalty=PENALTY,
            use_prior=arm == "mixed-kev",
            row_weights=mass,
        )
        _write_json(out / f"{arm}.json", dict(model))
    tree = CatBoostClassifier(
        iterations=40,
        depth=3,
        learning_rate=0.1,
        loss_function="Logloss",
        random_seed=237,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
    tree.fit(x, y, sample_weight=mass * len(y))
    tree.save_model(str(out / "mixed-catboost.cbm"))


def fit(args: argparse.Namespace) -> None:
    """Save one set of model weights per video, never using its ratings in its fit."""
    x, y, modes, videos, predictions = _source(args.panel, args.data)
    covariates = _read_probabilities(args.pilot_inputs)
    xp, yp = covariates[TASK], covariates[f"{TASK}_y"]
    pp = _read_probabilities(args.pilot_prior)[TASK]
    args.output.mkdir()
    for number, (video, held) in enumerate(video_folds(videos).items()):
        train = ~held & (y >= 0)
        if set(modes[train]) != set(MODALITIES):
            raise ValueError("every training fold must include both modalities")
        # Half of the total mass stays on the original fluorescence rows.
        mass = np.r_[
            np.full(len(xp), 1 / len(xp)), balance(modes[train], videos[train])
        ]
        out = args.output / str(number)
        out.mkdir()
        _fit_fold(
            np.concatenate((xp, x[train])),
            np.concatenate((pp, predictions["kev-pointer"][train])),
            np.r_[yp, y[train]],
            mass,
            out,
        )
        _write_json(
            out / "fold.json",
            {
                "held_video": video,
                "training_frames": (np.flatnonzero(train) + 1).tolist(),
                "held_frames": (np.flatnonzero(held) + 1).tolist(),
                "pilot_rows": len(xp),
                "training_videos": sorted(set(videos[train])),
            },
        )
    _write_json(
        args.output / "receipt.json",
        {
            "panel_sha256": sha256(args.panel / "panel.json"),
            "predictions_sha256": sha256(args.panel / "predictions.json"),
            "pilot_inputs_sha256": sha256(args.pilot_inputs),
            "pilot_prior_sha256": sha256(args.pilot_prior),
            "penalty": PENALTY,
        },
    )


def _predict_folds(args: argparse.Namespace) -> dict[str, NDArray]:
    panel, x = _inputs(args.panel)
    p = _focus_probabilities(args.panel / "kev-pointer.npz", len(x))[TASK]
    groups = np.array([r["video"] for r in panel["frames"]])
    predictions = {arm: np.empty_like(p, dtype=np.float64) for arm in LEARNED}
    for number, (video, held) in enumerate(video_folds(groups).items()):
        folder = args.models / str(number)
        fold = json.loads((folder / "fold.json").read_text())
        if (
            fold["held_video"] != video
            or fold["held_frames"] != (np.flatnonzero(held) + 1).tolist()
        ):
            raise ValueError("fold membership differs from the panel")
        for arm in LEARNED[:2]:
            model = json.loads((folder / f"{arm}.json").read_text())
            predictions[arm][held] = predict_correction(model, x[held], p[held])
        tree = CatBoostClassifier()
        tree.load_model(str(folder / "mixed-catboost.cbm"))
        predictions["mixed-catboost"][held] = tree.predict_proba(
            x[held], thread_count=1
        )
    return predictions


def evaluate(args: argparse.Namespace) -> None:
    """Reload models and score only their excluded videos."""
    receipt = json.loads((args.models / "receipt.json").read_text())
    for name, key in (
        ("panel.json", "panel_sha256"),
        ("predictions.json", "predictions_sha256"),
    ):
        if sha256(args.panel / name) != receipt[key]:
            raise ValueError("panel or prediction hashes differ from fit")
    predictions = _predict_folds(args)
    _, y, modes, videos, frozen = _source(args.panel, args.data)
    outputs = frozen | predictions
    masks = {"overall": y >= 0} | {
        mode: (modes == mode) & (y >= 0) for mode in MODALITIES
    }
    scores = {
        scope: {arm: qc_metrics(y[keep], p[keep]) for arm, p in outputs.items()}
        for scope, keep in masks.items()
    }
    folds = {
        video: {
            arm: qc_metrics(y[held & (y >= 0)], p[held & (y >= 0)])
            for arm, p in outputs.items()
        }
        for video, held in video_folds(videos).items()
    }
    args.output.mkdir()
    for arm, p in predictions.items():
        with (args.output / f"{arm}.npz").open("xb") as stream:
            np.savez_compressed(stream, image_qc=p)
    _write_json(
        args.output / "metrics.json",
        {
            "scope": "previously inspected Arcadia; leave-one-video-out diagnostic",
            "scores": scores,
            "by_video": folds,
        },
    )


def main() -> None:
    """Run fit or readback in a fresh process."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    train, score = (commands.add_parser(stage) for stage in ("fit", "evaluate"))
    for command in (train, score):
        command.add_argument("panel", type=Path)
        command.add_argument("data", type=Path)
        command.add_argument("output", type=Path)
    for name in ("pilot_inputs", "pilot_prior"):
        train.add_argument(name, type=Path)
    score.add_argument("models", type=Path)
    args = parser.parse_args()
    (fit if args.stage == "fit" else evaluate)(args)


if __name__ == "__main__":
    main()
