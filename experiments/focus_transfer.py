"""Compare frozen focus models on separately annotated Arcadia video frames."""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import tifffile
from numpy.typing import NDArray

from experiments.pointer_residual import ARMS, _write_json, apply_frozen
from experiments.transfer import _read_probabilities, verify_predictions
from morphcerna.datasets import sha256
from morphcerna.evaluation import qc_metrics
from morphcerna.experiment import feature_vector
from morphcerna.features import extract_features
from morphcerna.models import CLASS_COUNTS, load_model

TASK = "image_qc"
REVISION = "f2d454aa036ac17d2e0eea11332da6de35534b4e"
FILES = {
    "sampled_sequence.tif": (
        "962bf6941d7f5c3466989e7dfd93aad7926d6f37ff468a3317c73a159024eb7c"
    ),
    "focus_results_137659.csv": (
        "8bd3b52681aaf8d42d2d1fa7c66c5341c75ea4dcae0d20c437a815cbda5dfab3"
    ),
    "focus_results_242046.csv": (
        "d6422e1a7a58ba4d092647038f1684023ab341747c1cf4edc5ba97e1f72bd994"
    ),
    "focus_results_407790.csv": (
        "1c17ff79d568c6abfe4cfc2fcf1dd0688b7755b6725cc443ae469005c5b72df3"
    ),
    "focus_results_850365.csv": (
        "cf03f6df7f04660c8f90d97d8dbf7b48e85ad2eb0e2c1984245cf606874a9d69"
    ),
}
FRAME_LABEL = re.compile(r"t:(\d+)/(\d+) - (.+\.nd2 \(series \d+\))")
FRAMES = 180
DIC_START = 90
BASELINES = ("fixed", "lightgbm", "catboost", "tabpfn")
PREDICTIONS = ("kev-pointer", *ARMS, *BASELINES)


def consensus(votes: list[dict[int, int]], frames: int) -> NDArray:
    """Map strict majority to QC class order; mark tied observations as -1."""
    expected = set(range(1, frames + 1))
    if not votes or any(set(v) != expected or set(v.values()) - {0, 1} for v in votes):
        raise ValueError("every rater must label each frame exactly once with 0 or 1")
    counts = np.sum([[v[i] for i in sorted(expected)] for v in votes], axis=0)
    return np.where(2 * counts == len(votes), -1, (2 * counts < len(votes)).astype(int))


def series_ids(labels: list[str]) -> list[str]:
    """Recover original video names and refuse duplicate source frames."""
    groups, seen = [], set()
    for value in labels:
        match = FRAME_LABEL.fullmatch(value)
        if match is None or not 1 <= int(match[1]) <= int(match[2]):
            raise ValueError("invalid acquisition frame label")
        identity = (match[3], int(match[1]))
        if identity in seen:
            raise ValueError("duplicate source frame")
        seen.add(identity)
        groups.append(match[3])
    return groups


def _prepare(data: Path, out: Path) -> None:
    name = "sampled_sequence.tif"
    if sha256(data / name) != FILES[name]:
        raise ValueError("focus stack checksum differs")
    with tifffile.TiffFile(data / name) as tif:
        raw = tif.asarray()
        meta = tif.imagej_metadata or {}
        labels = meta.get("Labels", [])
        groups = series_ids(labels)
    if raw.ndim != 3 or len(raw) != FRAMES or len(groups) != FRAMES:  # noqa: PLR2004
        raise ValueError("expected the published 180-plane stack")
    if set(groups[:DIC_START]) & set(groups[DIC_START:]):
        raise ValueError("video spans both modalities")
    x = np.array([feature_vector(extract_features(image)) for image in raw])
    out.mkdir()
    with (out / "inputs.npz").open("xb") as stream:
        np.savez_compressed(stream, image_qc=x)
    _write_json(
        out / "panel.json",
        {
            "revision": REVISION,
            "stack_sha256": FILES[name],
            "inputs_sha256": sha256(out / "inputs.npz"),
            "frames": [
                {
                    "frame": i,
                    "source": label,
                    "video": group,
                    "modality": "brightfield" if i <= DIC_START else "DIC",
                }
                for i, (label, group) in enumerate(zip(labels, groups, strict=True), 1)
            ],
        },
    )


def _inputs(out: Path) -> tuple[dict, NDArray]:
    panel = json.loads((out / "panel.json").read_text())
    if sha256(out / "inputs.npz") != panel["inputs_sha256"]:
        raise ValueError("input checksum differs from frozen focus panel")
    return panel, _read_probabilities(out / "inputs.npz")[TASK]


def _predict(args: argparse.Namespace) -> None:
    _, x = _inputs(args.run)
    scores = load_model(args.models / args.family / TASK, checkpoint=args.checkpoint)
    with (args.run / f"{args.family}.npz").open("xb") as stream:
        np.savez_compressed(stream, image_qc=scores.predict_proba(x))


def _focus_probabilities(path: Path, count: int) -> dict[str, NDArray]:
    p = _read_probabilities(path)
    if p.keys() != {TASK} or p[TASK].shape != (count, CLASS_COUNTS[TASK]):
        raise ValueError(f"wrong focus prediction shape: {path.name}")
    values = p[TASK]
    if (
        not np.isfinite(values).all()
        or np.any((values < 0) | (values > 1))
        or not np.allclose(values.sum(axis=1), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError(f"invalid focus probabilities: {path.name}")
    return p


def _freeze(run: Path, correction: Path, digest: str) -> None:
    if sha256(correction) != digest:
        raise ValueError("frozen correction checksum differs")
    panel, x = _inputs(run)
    prior = _focus_probabilities(run / "kev-pointer.npz", len(x))
    models = json.loads(correction.read_text())["models"]
    for arm in ARMS:
        p = apply_frozen(models[arm], {TASK: x}, prior)
        with (run / f"{arm}.npz").open("xb") as stream:
            np.savez_compressed(stream, image_qc=p[TASK])
    hashes = {}
    for arm in PREDICTIONS:
        path = run / f"{arm}.npz"
        _focus_probabilities(path, len(x))
        hashes[arm] = sha256(path)
    _write_json(
        run / "predictions.json",
        {
            "panel_sha256": sha256(run / "panel.json"),
            "inputs_sha256": panel["inputs_sha256"],
            "correction_sha256": digest,
            "predictions": hashes,
        },
    )


def _rater(path: Path) -> dict[int, int]:
    if sha256(path) != FILES[path.name]:
        raise ValueError(f"annotation checksum differs: {path.name}")
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    labels = {int(r["Frame"]): int(r["InFocus"]) for r in rows}
    if len(rows) != len(labels):
        raise ValueError("duplicate frame in annotations")
    return labels


def _score(data: Path, run: Path, output: Path) -> None:
    panel, x = _inputs(run)
    frozen = json.loads((run / "predictions.json").read_text())
    if (
        sha256(run / "panel.json") != frozen["panel_sha256"]
        or panel["inputs_sha256"] != frozen["inputs_sha256"]
    ):
        raise ValueError("panel has changed since predictions were frozen")
    p = verify_predictions(
        {arm: run / f"{arm}.npz" for arm in PREDICTIONS}, frozen["predictions"]
    )
    raters = [_rater(data / n) for n in FILES if n.endswith(".csv")]
    y = consensus(raters, len(x))
    modes = np.array([r["modality"] for r in panel["frames"]])
    groups = np.array([r["video"] for r in panel["frames"]])
    selections = {"overall": y >= 0}
    for mode in ("brightfield", "DIC"):
        selections[mode] = (y >= 0) & (modes == mode)
    stats = {
        scope: {
            "n": int(keep.sum()),
            "videos": dict(Counter(groups[keep])),
            "classes": np.bincount(y[keep], minlength=2).tolist(),
            "models": {
                arm: qc_metrics(y[keep], values[TASK][keep])
                for arm, values in p.items()
            },
        }
        for scope, keep in selections.items()
    }
    _write_json(
        output,
        {
            "scope": "external video focus transfer, no fitting or threshold selection",
            "tied_frames": (np.flatnonzero(y < 0) + 1).tolist(),
            "scores": stats,
            "prediction_receipt_sha256": sha256(run / "predictions.json"),
            "by_rater": [
                {
                    arm: qc_metrics(
                        np.array([1 - votes[i] for i in range(1, len(x) + 1)]),
                        vals[TASK],
                    )["macro_f1"]
                    for arm, vals in p.items()
                }
                for votes in raters
            ],
        },
    )


def main() -> None:
    """Separate feature extraction, frozen predictions, and annotation scoring."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    for stage in ("prepare", "predict", "freeze", "score"):
        command = sub.add_parser(stage)
        command.add_argument("run", type=Path)
        if stage in ("prepare", "score"):
            command.add_argument("data", type=Path)
        if stage == "score":
            command.add_argument("output", type=Path)
        if stage == "predict":
            command.add_argument("models", type=Path)
            command.add_argument("family", choices=BASELINES)
            command.add_argument("--checkpoint", type=Path)
        if stage == "freeze":
            command.add_argument("correction", type=Path)
            command.add_argument("digest")
    args = parser.parse_args()
    if args.stage == "prepare":
        _prepare(args.data, args.run)
    elif args.stage == "predict":
        _predict(args)
    elif args.stage == "freeze":
        _freeze(args.run, args.correction, args.digest)
    else:
        _score(args.data, args.run, args.output)


if __name__ == "__main__":
    main()
