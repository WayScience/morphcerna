"""Run the original Kev pointer head as a separate zero-shot baseline."""

import argparse
import hashlib
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

UPSTREAM_CODE = "6b719c3c3f367295f6ef336f4f751cf5ff970abc"
HEAD_SHA256 = "f400bd12802b2b105ae45d6b03774a158a3db4fccff42413734ddca2e5c920b6"
TASKS = ("image_qc", "algorithm_selection", "parameter_configuration")


def decision_record(row: NDArray, task: str) -> dict:
    """Render only measurements, the task objective, and permitted choices."""
    from morphcerna.experiment import ALGORITHMS, QC_CLASSES
    from morphcerna.features import FEATURE_MAP
    from morphcerna.segmentation import GRID

    expected = len(FEATURE_MAP) + (task == "parameter_configuration")
    if row.shape != (expected,):
        raise ValueError("invalid pointer feature width")
    state = "\n".join(
        f"{name}: {v:.5g}" if np.isfinite(v) else f"{name}: missing"
        for name, v in zip(FEATURE_MAP, row[: len(FEATURE_MAP)], strict=True)
    )
    if task == "image_qc":
        question = "Is the DNA microscopy image in focus or out of focus?"
        options = list(QC_CLASSES)
    elif task == "algorithm_selection":
        question = "Which method will best separate individual nuclei in this image?"
        options = list(ALGORITHMS)
    elif task == "parameter_configuration":
        index = row[-1]
        if index not in range(len(ALGORITHMS)):
            raise ValueError("invalid pointer algorithm index")
        algorithm = ALGORITHMS[int(index)]
        state += f"\nSelected algorithm: {algorithm}"
        question = "Which configuration will best separate individual nuclei?"
        options = [
            f"Threshold scale {p['threshold_scale']}; "
            f"minimum area {p['min_area']} pixels"
            for p in GRID[algorithm]
        ]
    else:
        raise ValueError("unknown pointer task")
    return {
        "state": state,
        "questions": [{"instr": question, "options": options, "label": 0}],
    }


def _prepare(inputs: Path, output: Path) -> None:
    with np.load(inputs, allow_pickle=False) as data:
        records = {
            key: [decision_record(row, key) for row in data[key]]
            for key in TASKS
            if key in data.files
        }
    if not records or any(not rows for rows in records.values()):
        raise ValueError("pointer needs nonempty task inputs")
    with output.open("x") as stream:
        json.dump(records, stream, allow_nan=False)


def _revision(path: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(path), *args], text=True, timeout=10
    ).strip()


def _verify_upstream(path: Path) -> None:
    if _revision(path, "rev-parse", "HEAD") != UPSTREAM_CODE or _revision(
        path, "status", "--porcelain"
    ):
        raise ValueError("Kev pointer requires the clean pinned upstream checkout")


def _load(args: argparse.Namespace) -> tuple:
    import torch

    from experiments.kev import (
        ADAPTER_SHA256,
        BASE_REVISION,
        BASE_SHA256,
        BASE_SHARD,
        _digest,
    )

    _verify_upstream(args.upstream)
    hashes = {
        args.base / BASE_SHARD: BASE_SHA256,
        args.adapter / "adapter_model.safetensors": ADAPTER_SHA256,
        args.adapter / "head.pt": HEAD_SHA256,
    }
    if any(_digest(path) != value for path, value in hashes.items()):
        raise ValueError("Kev pointer checkpoint digest differs")
    torch.set_num_threads(args.threads)
    sys.path.insert(0, str(args.upstream.resolve()))
    checkpoint = importlib.import_module("kev.checkpoint")
    upstream = importlib.import_module("kev.model")
    ck = checkpoint.Checkpoint(str(args.adapter))
    if (
        ck.meta.base != "Qwen/Qwen3.5-0.8B-Base"
        or ck.meta.base_revision != BASE_REVISION
    ):
        raise ValueError("pointer base metadata differs from pinned Qwen")
    # Point the upstream loader to the verified local files.
    ck.meta.base = str(args.base.resolve())
    ck.meta.base_revision = None
    tok, model = ck.load("cpu", checkpoint.LoadOptions(merge=False, backend="torch"))
    return torch, upstream, tok, model


def _predict(args: argparse.Namespace) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    start = perf_counter()
    torch, upstream, tok, model = _load(args)
    load_seconds = perf_counter() - start
    outputs = {}
    durations = {}
    records = json.loads(args.records.read_text())
    with torch.no_grad():
        for task, rows in records.items():
            start = perf_counter()
            outputs[task] = np.stack(
                [
                    model.probs(upstream.admit(model, tok, row))[0].numpy()
                    for row in rows
                ]
            )
            durations[task] = perf_counter() - start
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, allow_pickle=False, **outputs)
    with args.output.with_suffix(".json").open("x") as stream:
        json.dump(
            {
                "code_revision": UPSTREAM_CODE,
                "head_sha256": HEAD_SHA256,
                "records_sha256": hashlib.sha256(args.records.read_bytes()).hexdigest(),
                "temperature": model.head.temperature,
                "load_seconds": load_seconds,
                "batch_seconds": durations,
            },
            stream,
            indent=2,
            allow_nan=False,
        )


def main() -> None:
    """Render a frozen input file or score it with the untouched upstream model."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("inputs", type=Path)
    prepare.add_argument("output", type=Path)
    predict = commands.add_parser("predict")
    predict.add_argument("records", type=Path)
    predict.add_argument("output", type=Path)
    for name in ("base", "adapter", "upstream"):
        predict.add_argument(f"--{name}", type=Path, required=True)
    predict.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.stage == "prepare":
        _prepare(args.inputs, args.output)
    else:
        _predict(args)


if __name__ == "__main__":
    main()
