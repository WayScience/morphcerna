"""Evaluate frozen segmentation decisions on the HeLaCytoNuc nuclei panel."""

import argparse
import io
import json
from collections.abc import Iterator
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from numpy.typing import NDArray
from PIL import Image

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

DATASET = "HeLaCytoNuc"
DOI = "10.14278/rodare.3001"
LICENSE = "CC-BY-4.0"
ARCHIVE_SHA256 = "9f50e9b5df435cafb95d3434571df5cf70e0af387f5cdeb06081fb521f5ded0e"
CONDITION = "hela-fluorescence"
BLUE = 2
ARMS_ALL = ("kev-pointer", *ARMS, "fixed", "lightgbm", "catboost")


def _load(data: bytes) -> NDArray:
    with Image.open(io.BytesIO(data)) as image:
        return np.asarray(image)


MEMBER_KINDS = (
    ("images/", "image"),
    ("nuclei_masks/", "nuclei"),
    ("cytoplasm_masks/", "cytoplasm"),
)
COMPLETE_MEMBERS = 3


def _pairs(names: list[str]) -> dict[str, dict[str, str]]:
    """Map each image id to its image, nucleus, and cytoplasm members."""
    pairs: dict[str, dict[str, str]] = {}
    for name in names:
        lower = name.lower()
        for folder, kind in MEMBER_KINDS:
            if folder in lower and lower.endswith((".tif", ".tiff", ".png")):
                stem = name.partition(folder)[2].rsplit(".", 1)[0]
                pairs.setdefault(stem, {})[kind] = name
    missing = [
        stem for stem, members in pairs.items() if len(members) != COMPLETE_MEMBERS
    ]
    if not pairs or missing:
        raise ValueError(f"unpaired image or mask entries: {sorted(missing)[:3]}")
    return pairs


def fields(
    archive: Path, *, with_masks: bool, expected: str = ARCHIVE_SHA256
) -> Iterator[Field]:
    """Decode every published test image with its human nucleus masks."""
    if sha256(archive) != expected:
        raise ValueError("HeLaCytoNuc archive SHA-256 differs from the pinned release")
    with ZipFile(archive) as data:
        names = data.namelist()
        if len(names) != len(set(names)):
            raise ValueError("duplicate archive members")
        for stem in sorted(_pairs(names)):
            members = _pairs(names)[stem]
            blue = _load(data.read(members["image"]))
            if blue.ndim != 3 or blue.shape[2] < 3:  # noqa: PLR2004
                raise ValueError(f"expected an RGB image: {stem}")
            pixels = np.ascontiguousarray(blue[..., BLUE])
            mask = None
            if with_masks:
                labels = _load(data.read(members["nuclei"]))
                if (
                    labels.shape != pixels.shape
                    or labels.min() != 0
                    or not labels.max() < np.iinfo(np.uint16).max
                ):
                    raise ValueError(f"invalid reference labels: {stem}")
                mask = np.asarray(labels, dtype=np.uint16)
            yield Field(
                DATASET,
                stem,
                "specimen-unresolved",
                "test",
                CONDITION,
                pixels,
                mask,
            )


def _prepare(archive: Path, run: Path) -> None:
    run.mkdir(exist_ok=True)
    fields_out, vectors = [], []
    for field in fields(archive, with_masks=False):
        start = perf_counter()
        features = extract_features(field.pixels)
        vectors.append(feature_vector(features))
        fields_out.append(
            {
                "image_id": field.image_id,
                "group": field.group,
                "condition": field.condition,
                "features": features,
                "feature_seconds": perf_counter() - start,
            }
        )
    if not fields_out:
        raise ValueError("no HeLaCytoNuc test rows")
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
            "license": LICENSE,
            "archive_sha256": ARCHIVE_SHA256,
            "input_sha256": sha256(run / "inputs.npz"),
            "nuclear_channel": "RGB blue",
            "fields": fields_out,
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
    for arm in ARMS_ALL:
        _validate_predictions(
            _read_probabilities(run / f"{arm}.npz"), len(panel["fields"])
        )
    _write_json(
        run / "prediction-receipt.json",
        {
            "correction_sha256": digest,
            "panel_sha256": sha256(run / "panel.json"),
            "predictions": {arm: sha256(run / f"{arm}.npz") for arm in ARMS_ALL},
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
        fields(archive, with_masks=True), panel["fields"], strict=True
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
            "scope": "external nuclei panel, no refit, specimen IDs unresolved",
            "oracle_sha256": sha256(run / "oracle.json"),
            "prediction_receipt_sha256": sha256(run / "prediction-receipt.json"),
            "results": score_predictions(rows, outputs),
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
