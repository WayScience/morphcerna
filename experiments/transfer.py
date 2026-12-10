"""Evaluate frozen segmentation decisions on the Aitslab-bioimaging1 test archive."""

import argparse
import io
import json
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from experiments.verify_comparison import _paired, _require_match
from morphcerna.datasets import Field, sha256
from morphcerna.evaluation import segmentation_metrics
from morphcerna.experiment import ALGORITHMS, Record, feature_vector
from morphcerna.features import extract_features
from morphcerna.models import CLASS_COUNTS, load_model
from morphcerna.segmentation import GRID, instance_f1, segment

DATASET = "Aitslab-bioimaging1"
DOI = "10.5281/zenodo.6657260"
ARCHIVE_SHA256 = "377dc719c4eaf9bfa30273f7e3a4042d98dbbfc4a1c4af2a467879237bff592f"
IMAGE_NAME = re.compile(
    r"test_nuclei/images/(MFGTMPcx7_(\d{12})_[A-P]\d{2}f\d{2}d\d)\.png"
)
TASKS: tuple[str, ...] = ("algorithm_selection", "parameter_configuration")


def decode_rgb_instances(rgb: NDArray) -> NDArray:
    """Give each distinct nonblack color one instance label."""
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:  # noqa: PLR2004
        raise ValueError("expected a 24-bit RGB annotation")
    red, green, blue = np.moveaxis(rgb.astype(np.uint32), -1, 0)
    packed = (red << 16) | (green << 8) | blue
    colors = np.union1d(np.unique(packed), [0])
    return np.searchsorted(colors, packed).reshape(packed.shape)


def _png(data: ZipFile, name: str, mode: str) -> NDArray:
    with Image.open(io.BytesIO(data.read(name))) as image:
        if image.mode != mode:
            raise ValueError(f"unexpected PNG mode for {name}")
        return np.asarray(image)


def aits_fields(
    archive: Path, *, expected: str = ARCHIVE_SHA256, with_masks: bool
) -> Iterator[Field]:
    """Read the fixed split and leave masks unopened during prediction."""
    if sha256(archive) != expected:
        raise ValueError("Aitslab archive SHA-256 mismatch")
    with ZipFile(archive) as data:
        names = [name for name in data.namelist() if name.endswith(".png")]
        if len(set(names)) != len(names):
            raise ValueError("duplicate PNG entries")
        matches = [
            (name, m) for name in sorted(names) if (m := IMAGE_NAME.fullmatch(name))
        ]
        annotations = {
            f"test_nuclei/annotations/{m[1]}_objects.png" for _, m in matches
        }
        if not matches or set(names) != annotations | {name for name, _ in matches}:
            raise ValueError("unexpected or unpaired image/annotation names")
        for name, match in matches:
            pixels = _png(data, name, "L")
            mask = None
            if with_masks:
                mask = decode_rgb_instances(
                    _png(data, f"test_nuclei/annotations/{match[1]}_objects.png", "RGB")
                )
                if mask.shape != pixels.shape:
                    raise ValueError(f"image and annotation shapes differ: {match[1]}")
            yield Field(
                DATASET, match[1], match[2], "test", "cx7_8bit_png", pixels, mask
            )


def _validate_predictions(predictions: dict[str, NDArray], fields: int) -> None:
    counts = dict(zip(TASKS, (fields, fields * len(ALGORITHMS)), strict=True))
    if set(predictions) != set(TASKS):
        raise ValueError("invalid predictions: unexpected task set")
    for task, values in predictions.items():
        if (
            values.shape != (counts[task], CLASS_COUNTS[task])
            or not np.isfinite(values).all()
            or np.any((values < 0) | (values > 1))
            or not np.allclose(values.sum(axis=1), 1, atol=1e-6, rtol=0)
        ):
            raise ValueError(f"invalid predictions: {task}")


def score_predictions(
    rows: list[Record], predictions: dict[str, dict[str, NDArray]]
) -> dict:
    """Score identical field rows for each arm and compare with the fixed recipe."""
    if not rows or "fixed" not in predictions:
        raise ValueError("scores need annotated fields and the fixed recipe")
    results = {}
    for arm, probabilities in predictions.items():
        _validate_predictions(probabilities, len(rows))
        results[arm] = segmentation_metrics(
            rows, *(probabilities[task] for task in TASKS)
        )
    for score in results.values():
        pair = _paired(score, results["fixed"])
        pair["by_acquisition_id"] = pair.pop("by_plate")
        score["paired_vs_fixed"] = pair
    return results


def _write_json(path: Path, value: object) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _prepare(archive: Path, run: Path) -> None:
    run.mkdir()
    fields, vectors = [], []
    for field in aits_fields(archive, with_masks=False):
        start = perf_counter()
        features = extract_features(field.pixels)
        vectors.append(feature_vector(features))
        fields.append(
            {
                "image_id": field.image_id,
                "group": field.group,
                "feature_seconds": perf_counter() - start,
                "features": features,
            }
        )
    np.savez_compressed(
        run / "inputs.npz",
        algorithm_selection=np.asarray(vectors),
        parameter_configuration=np.asarray(
            [[*v, float(i)] for v in vectors for i in range(len(ALGORITHMS))]
        ),
    )
    _write_json(
        run / "panel.json",
        {
            "archive_sha256": ARCHIVE_SHA256,
            "doi": DOI,
            "license": "CC-BY-4.0",
            "input_sha256": sha256(run / "inputs.npz"),
            "fields": fields,
        },
    )


def _tabular(run: Path, models: Path, family: str, checkpoint: Path | None) -> None:
    with np.load(run / "inputs.npz", allow_pickle=False) as inputs:
        scores = {
            task: load_model(
                models / family / task, checkpoint=checkpoint
            ).predict_proba(inputs[task])
            for task in TASKS
        }
    _validate_predictions(scores, len(scores["algorithm_selection"]))
    with (run / f"{family}.npz").open("xb") as out:
        np.savez_compressed(
            out,
            algorithm_selection=scores["algorithm_selection"],
            parameter_configuration=scores["parameter_configuration"],
        )


def _read_probabilities(path: Path) -> dict[str, NDArray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _oracle(field: Field, features: dict) -> Record:
    if field.mask is None:
        raise ValueError("external scoring requires an annotation")
    utilities: dict[str, list[float]] = {}
    timings: dict[str, list[float]] = {}
    for algorithm, entries in GRID.items():
        utilities[algorithm], timings[algorithm] = [], []
        for entry in entries:
            start = perf_counter()
            labels = segment(field.pixels, algorithm, entry)
            timings[algorithm].append(perf_counter() - start)
            utilities[algorithm].append(instance_f1(field.mask, labels))
    return Record(
        dataset=field.dataset,
        image_id=field.image_id,
        group=field.group,
        split=field.split,
        condition=field.condition,
        features=features["features"],
        feature_seconds=features["feature_seconds"],
        utilities=utilities,
        segment_seconds=timings,
        qc_label=None,
    )


def _evaluate(archive: Path, run: Path, predictions: dict[str, Path]) -> None:
    panel = json.loads((run / "panel.json").read_text())
    if sha256(run / "inputs.npz") != panel["input_sha256"]:
        raise ValueError("external prediction inputs differ from the frozen panel")
    panel_rows = panel["fields"]
    digest = {arm: sha256(path) for arm, path in predictions.items()}
    scores = {arm: _read_probabilities(path) for arm, path in predictions.items()}
    for values in scores.values():
        _validate_predictions(values, len(panel_rows))
    _write_json(run / "prediction-hashes.json", digest)
    rows = []
    for field, metadata in zip(
        aits_fields(archive, with_masks=True), panel_rows, strict=True
    ):
        if (field.image_id, field.group) != (metadata["image_id"], metadata["group"]):
            raise ValueError("external prediction order differs from the mask panel")
        rows.append(_oracle(field, metadata))
    _write_json(run / "oracle.json", rows)
    _write_json(
        run / "metrics.json",
        {
            "scope": "external segmentation only; no refit or focus labels",
            "dataset": DATASET,
            "oracle_sha256": sha256(run / "oracle.json"),
            "panel_sha256": sha256(run / "panel.json"),
            "input_sha256": panel["input_sha256"],
            "predictions_sha256": digest,
            "acquisition_counts": Counter(r["group"] for r in rows),
            "results": score_predictions(rows, scores),
        },
    )


def verify_predictions(
    paths: dict[str, Path], expected: dict[str, str]
) -> dict[str, dict[str, NDArray]]:
    """Reject a changed prediction file before decoding any probabilities."""
    if paths.keys() != expected.keys():
        raise ValueError("prediction arms differ from the frozen receipt")
    for arm, path in paths.items():
        if sha256(path) != expected[arm]:
            raise ValueError(f"prediction hash differs: {arm}")
    return {arm: _read_probabilities(path) for arm, path in paths.items()}


def _verify(run: Path, predictions: dict[str, Path]) -> None:
    receipt = json.loads((run / "metrics.json").read_text())
    for filename, digest in (
        ("panel.json", "panel_sha256"),
        ("inputs.npz", "input_sha256"),
        ("oracle.json", "oracle_sha256"),
    ):
        if sha256(run / filename) != receipt[digest]:
            raise ValueError(f"external receipt hash differs: {filename}")
    scores = verify_predictions(predictions, receipt["predictions_sha256"])
    rows = json.loads((run / "oracle.json").read_text())
    _require_match(score_predictions(rows, scores), receipt["results"], "external test")
    _require_match(
        dict(Counter(r["group"] for r in rows)), receipt["acquisition_counts"], "groups"
    )
    print(f"Verified {len(scores)} model arms on {len(rows)} external fields")


def main() -> None:
    """Prepare unlabeled inputs, predict a tabular arm, or score frozen predictions."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("archive", type=Path)
    prepare.add_argument("run", type=Path)
    predict = commands.add_parser("predict-tabular")
    predict.add_argument("run", type=Path)
    predict.add_argument("models", type=Path)
    predict.add_argument("family", choices=("fixed", "lightgbm", "catboost", "tabpfn"))
    predict.add_argument("--checkpoint", type=Path)
    score = commands.add_parser("evaluate")
    score.add_argument("archive", type=Path)
    verify = commands.add_parser("verify")
    for command in (score, verify):
        command.add_argument("run", type=Path)
        command.add_argument(
            "--prediction",
            action="append",
            required=True,
            nargs=2,
            metavar=("ARM", "NPZ"),
        )
    args = parser.parse_args()
    if args.stage == "prepare":
        _prepare(args.archive, args.run)
    elif args.stage == "predict-tabular":
        _tabular(args.run, args.models, args.family, args.checkpoint)
    else:
        predictions = {arm: Path(path) for arm, path in args.prediction}
        if len(predictions) != len(args.prediction) or "fixed" not in predictions:
            parser.error("supply distinct prediction arms including fixed")
        if args.stage == "verify":
            _verify(args.run, predictions)
        else:
            _evaluate(args.archive, args.run, predictions)


if __name__ == "__main__":
    main()
