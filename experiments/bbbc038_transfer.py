"""Evaluate frozen segmentation decisions on the BBBC038 nuclei panel."""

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

DATASET = "BBBC038v1"
DOI = "10.1038/s41592-019-0612-7"
LICENSE = "CC0-1.0"
ARCHIVE_SHA256 = "dcb6edc2690f137406638b2309581a71522c4dff19157d118453b448dcddcb68"
CONDITION = "diverse-staining"
RGBA = 4
OPAQUE_ALPHA = 255
ARMS_ALL = ("kev-pointer", *ARMS, "fixed", "lightgbm", "catboost")


def _png(data: bytes) -> NDArray:
    with Image.open(io.BytesIO(data)) as image:
        return np.asarray(image)


def _grayscale(values: NDArray) -> NDArray:
    if values.ndim != 3 or values.shape[-1] not in (3, RGBA):  # noqa: PLR2004
        raise ValueError("expected one RGB or RGBA plane")
    if values.shape[-1] == RGBA and not (values[..., 3] == OPAQUE_ALPHA).all():
        raise ValueError("alpha channel must be uniform")
    return np.mean(values[..., :3].astype(np.float64), axis=2)


def _pairs(names: list[str]) -> dict[str, list[str]]:
    """Map each image stem to its one image member and its mask members."""
    pairs: dict[str, list[str]] = {}
    for name in names:
        if name.endswith(".png") and ("/images/" in name or "/masks/" in name):
            prefix = name.partition("/images/")[0]
            if "/images/" not in name:
                prefix = name.partition("/masks/")[0]
            pairs.setdefault(prefix, []).append(name)
    if not pairs or any(
        len([name for name in members if name.startswith(f"{stem}/images/")]) != 1
        for stem, members in pairs.items()
    ):
        raise ValueError("unpaired image or mask directories")
    return pairs


def _reference(data: ZipFile, members: list[str], shape: tuple[int, ...]) -> NDArray:
    """Paint every per-instance mask into one label image, refusing overlap."""
    mask = np.zeros(shape, dtype=np.uint16)
    for index, member in enumerate(members, 1):
        plane = _png(data.read(member))
        painted = mask[plane > 0]
        if plane.shape != shape or (painted > 0).any():
            raise ValueError(f"invalid or overlapping reference mask: {member}")
        mask[plane > 0] = index
    return mask


def dsb_fields(
    archive: Path, *, with_masks: bool, expected: str = ARCHIVE_SHA256
) -> Iterator[Field]:
    """Decode every stage1 training image and its instance masks."""
    if sha256(archive) != expected:
        raise ValueError("BBBC038 archive SHA-256 differs from the pinned release")
    with ZipFile(archive) as data:
        names = data.namelist()
        if len(names) != len(set(names)):
            raise ValueError("duplicate archive members")
        pairs = _pairs(names)
        for stem in sorted(pairs):
            members = pairs[stem]
            mask_names = sorted(
                name for name in members if name.startswith(f"{stem}/masks/")
            )
            if not mask_names:
                raise ValueError(f"image without reference masks: {stem}")
            pixels = _grayscale(_png(data.read(f"{stem}/images/{stem}.png")))
            mask = _reference(data, mask_names, pixels.shape) if with_masks else None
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
    fields, vectors = [], []
    for field in dsb_fields(archive, with_masks=False):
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
        raise ValueError("no BBBC038 training rows")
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
    arms = ARMS_ALL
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
        dsb_fields(archive, with_masks=True), panel["fields"], strict=True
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
            "by_condition": {
                condition: len([r for r in rows if r["condition"] == condition])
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
