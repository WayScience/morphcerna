"""Prepare independent fixed-partition feature and oracle records."""

import argparse
import json
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from time import perf_counter
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from .datasets import BBBC039_SHA256, Field, bbbc006, bbbc039, sha256
from .features import FEATURE_MAP, extract_features
from .segmentation import GRID, instance_f1, segment

ALGORITHMS = tuple(GRID)
QC_CLASSES = ("in_focus", "out_of_focus")


class Record(TypedDict):
    """A row of inputs and separately named evaluation-only targets."""

    dataset: str
    image_id: str
    group: str
    split: str
    condition: str
    features: dict[str, float | None]
    feature_seconds: float
    utilities: dict[str, list[float]]
    segment_seconds: dict[str, list[float]]
    qc_label: str | None


def field_record(field: Field) -> Record:
    """Measure before consulting reference labels; evaluate the full equal grid."""
    start = perf_counter()
    features = extract_features(field.pixels)
    seconds = perf_counter() - start
    utilities: dict[str, list[float]] = {}
    segment_seconds: dict[str, list[float]] = {}
    if field.mask is not None:
        for algorithm, entries in GRID.items():
            utilities[algorithm], segment_seconds[algorithm] = [], []
            for parameters in entries:
                start = perf_counter()
                result = segment(field.pixels, algorithm, parameters)
                segment_seconds[algorithm].append(perf_counter() - start)
                utilities[algorithm].append(instance_f1(field.mask, result))
    return Record(
        dataset=field.dataset,
        image_id=field.image_id,
        group=field.group,
        split=field.split,
        condition=field.condition,
        features=features,
        feature_seconds=seconds,
        utilities=utilities,
        segment_seconds=segment_seconds,
        qc_label=field.qc_label,
    )


def feature_vector(features: dict[str, float | None]) -> list[float]:
    """Build the allowlisted vector without targets, split, or FOV identifiers."""
    return [
        np.nan if value is None else value
        for key in FEATURE_MAP
        for value in [features[key]]
    ]


def training_arrays(
    records: Iterable[Record], task: str, split: str
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Build the task matrix for a single explicitly selected partition."""
    features: list[list[float]] = []
    targets: list[int] = []
    for record in records:
        if record["split"] != split:
            continue
        values = feature_vector(record["features"])
        utilities = record["utilities"]
        if task == "image_qc" and record["qc_label"] is not None:
            features.append(values)
            targets.append(QC_CLASSES.index(record["qc_label"]))
        elif task == "algorithm_selection" and utilities:
            features.append(values)
            targets.append(int(np.argmax([max(utilities[a]) for a in ALGORITHMS])))
        elif task == "parameter_configuration" and utilities:
            for i, algorithm in enumerate(ALGORITHMS):
                features.append([*values, float(i)])
                targets.append(int(np.argmax(utilities[algorithm])))
    width = len(FEATURE_MAP) + (task == "parameter_configuration")
    return np.asarray(features, dtype=np.float64).reshape(-1, width), np.asarray(
        targets
    )


def read_records(path: Path) -> list[Record]:
    """Read saved audited feature/target rows."""
    return [json.loads(line) for line in path.read_text().splitlines()]


def _prepare(
    seg_root: Path, qc_root: Path, split: str, output: Path, workers: int
) -> None:
    for file, checksum in BBBC039_SHA256.items():
        if sha256(seg_root / file) != checksum:
            raise ValueError(f"BBBC039 checksum mismatch: {file}")
    sources = {"BBBC006": bbbc006(qc_root, split), "BBBC039": bbbc039(seg_root, split)}
    # Small chunks keep decoded images and reference masks bounded in memory.
    with (
        ThreadPoolExecutor(max_workers=workers) as executor,
        output.open("x") as stream,
    ):
        for source, fields in sources.items():
            count = 0
            while batch := list(islice(fields, workers)):
                for row in executor.map(field_record, batch):
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    count += 1
                stream.flush()
            print(f"{split}: {count} {source} fields", flush=True)


def main() -> None:
    """Prepare one partition; hold out test until all candidates are frozen."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seg", type=Path, required=True)
    parser.add_argument("--qc", type=Path, required=True)
    parser.add_argument(
        "--split", choices=("train", "validation", "test"), required=True
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    _prepare(args.seg, args.qc, args.split, args.out, args.workers)


if __name__ == "__main__":
    main()
