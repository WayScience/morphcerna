"""Evaluate frozen segmentation decisions on the Kromp BioStudies test split."""

import argparse
import csv
import io
import json
from collections.abc import Iterator
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from skimage.measure import label

from experiments.pointer_residual import ARMS, apply_frozen
from experiments.transfer import (
    _oracle,
    _read_probabilities,
    _validate_predictions,
    _write_json,
    score_predictions,
    verify_predictions,
)
from morphcerna.datasets import Field, sha256
from morphcerna.experiment import ALGORITHMS, feature_vector
from morphcerna.features import extract_features

DATASET = "S-BSST265"
DOI = "10.1038/s41597-020-00608-w"
ARCHIVE_SHA256 = "8285987ed4d57c46a46a55a33c1c085875ea41f429b59cde31d249741aa07ad1"


def _tiff(data: ZipFile, member: str, *, allow_rgb: bool = False) -> NDArray:
    with Image.open(io.BytesIO(data.read(member))) as image:
        values = np.asarray(image)
        if allow_rgb and image.mode == "RGB":
            gray = values[..., 0]
            if np.all(values == gray[..., None]):
                values = gray
        if values.ndim != 2 or getattr(image, "n_frames", 1) != 1:  # noqa: PLR2004
            raise ValueError(f"expected one grayscale plane: {member}")
        return values


def kromp_fields(
    archive: Path, *, with_masks: bool, expected: str = ARCHIVE_SHA256
) -> Iterator[Field]:
    """Read publisher test rows; do not treat test classes as specimen IDs."""
    if sha256(archive) != expected:
        raise ValueError("Kromp archive SHA-256 differs")
    with ZipFile(archive) as data:
        names = data.namelist()
        if len(names) != len(set(names)):
            raise ValueError("duplicate archive members")
        text = data.read("image_description.csv").decode("utf-8-sig")
        metadata = list(csv.DictReader(io.StringIO(text), delimiter=";"))
        ids = {row["Image_Name"] for row in metadata}
        if len(ids) != len(metadata) or any(not i or Path(i).name != i for i in ids):
            raise ValueError("invalid or duplicate image IDs")
        for folder in ("rawimages", "groundtruth"):
            members = {name for name in names if name.startswith(f"{folder}/")}
            members.discard(f"{folder}/")
            if members != {f"{folder}/{i}.tif" for i in ids}:
                raise ValueError(f"unpaired TIFF members: {folder}")
        for row in sorted(metadata, key=lambda r: r["Image_Name"]):
            if row["Train-/Testset split"] != "test":
                continue
            key = row["Image_Name"]
            pixels = _tiff(data, f"rawimages/{key}.tif", allow_rgb=True)
            mask = _tiff(data, f"groundtruth/{key}.tif") if with_masks else None
            if mask is not None and (
                mask.shape != pixels.shape
                or not np.issubdtype(mask.dtype, np.integer)
                or mask.min() != 0
            ):
                raise ValueError(f"invalid labeled mask: {key}")
            yield Field(
                DATASET,
                key,
                "specimen-unresolved",
                "test",
                row["Testset class"],
                pixels,
                None
                if mask is None
                else np.asarray(label(mask, background=0, connectivity=2)),
            )


def _prepare(archive: Path, run: Path) -> None:
    run.mkdir()
    fields, vectors = [], []
    for field in kromp_fields(archive, with_masks=False):
        start = perf_counter()
        features = extract_features(field.pixels)
        vectors.append(feature_vector(features))
        fields.append(
            {
                "image_id": field.image_id,
                "group": field.group,
                "condition": field.condition,
                "features": features,
                "feature_seconds": perf_counter() - start,
            }
        )
    if not fields:
        raise ValueError("no publisher test rows")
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
            "dataset": DATASET,
            "paper_doi": DOI,
            "license": "CC0-1.0",
            "archive_sha256": ARCHIVE_SHA256,
            "input_sha256": sha256(run / "inputs.npz"),
            "fields": fields,
        },
    )


def _freeze(run: Path, artifact: Path, digest: str) -> None:
    if sha256(artifact) != digest:
        raise ValueError("correction SHA-256 differs")
    panel = json.loads((run / "panel.json").read_text())
    if sha256(run / "inputs.npz") != panel["input_sha256"]:
        raise ValueError("inputs differ from panel")
    x = _read_probabilities(run / "inputs.npz")
    prior = _read_probabilities(run / "kev-pointer.npz")
    _validate_predictions(prior, len(panel["fields"]))
    models = json.loads(artifact.read_text())["models"]
    for arm in ARMS:
        p = apply_frozen(models[arm], x, prior)
        with (run / f"{arm}.npz").open("xb") as out:
            np.savez_compressed(
                out,
                algorithm_selection=p["algorithm_selection"],
                parameter_configuration=p["parameter_configuration"],
            )
    arms = ("kev-pointer", *ARMS, "fixed", "lightgbm", "catboost")
    for arm in arms:
        _validate_predictions(
            _read_probabilities(run / f"{arm}.npz"), len(panel["fields"])
        )
    _write_json(
        run / "prediction-receipt.json",
        {
            "correction_sha256": digest,
            "panel_sha256": sha256(run / "panel.json"),
            "predictions": {arm: sha256(run / f"{arm}.npz") for arm in arms},
        },
    )


def _score(archive: Path, run: Path) -> None:
    receipt = json.loads((run / "prediction-receipt.json").read_text())
    if sha256(run / "panel.json") != receipt["panel_sha256"]:
        raise ValueError("panel differs from frozen predictions")
    panel = json.loads((run / "panel.json").read_text())
    if sha256(run / "inputs.npz") != panel["input_sha256"]:
        raise ValueError("inputs differ from frozen predictions")
    hashes = receipt["predictions"]
    outputs = verify_predictions({arm: run / f"{arm}.npz" for arm in hashes}, hashes)
    rows = []
    for field, metadata in zip(
        kromp_fields(archive, with_masks=True), panel["fields"], strict=True
    ):
        if (field.image_id, field.condition) != (
            metadata["image_id"],
            metadata["condition"],
        ):
            raise ValueError("input and reference rows differ")
        rows.append(_oracle(field, metadata))
    _write_json(run / "oracle.json", rows)
    _write_json(
        run / "metrics.json",
        {
            "scope": "external segmentation, no refit, specimen IDs unresolved",
            "oracle_sha256": sha256(run / "oracle.json"),
            "prediction_receipt_sha256": sha256(run / "prediction-receipt.json"),
            "results": score_predictions(rows, outputs),
            "by_test_class": {
                condition: [r["image_id"] for r in rows if r["condition"] == condition]
                for condition in sorted({r["condition"] for r in rows})
            },
        },
    )


def main() -> None:
    """Prepare inputs, freeze predictions, or score without changing models."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    for stage in ("prepare", "score", "freeze"):
        command = sub.add_parser(stage)
        command.add_argument("run", type=Path)
        if stage == "freeze":
            command.add_argument("artifact", type=Path)
            command.add_argument("digest")
        else:
            command.add_argument("archive", type=Path)
    args = parser.parse_args()
    if args.stage == "prepare":
        _prepare(args.archive, args.run)
    elif args.stage == "freeze":
        _freeze(args.run, args.artifact, args.digest)
    else:
        _score(args.archive, args.run)


if __name__ == "__main__":
    main()
