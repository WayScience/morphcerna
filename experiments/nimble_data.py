"""Write the pilot train and validation rows used to fine-tune Nimble.

Only the train and validation splits are ever opened. The pilot test split and
every external panel stay untouched by fitting.
"""

import argparse
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from morphcerna.experiment import read_records, training_arrays

SPLITS = ("train", "validation")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _has_label(record: Mapping, task: str) -> bool:
    """Whether this row carries the target of the task."""
    if task == "image_qc":
        return record["qc_label"] is not None
    return bool(record["utilities"])


def export(benchmark: Path, out: Path, task: str = "algorithm_selection") -> dict:
    """Save x, y and the group of each labelled row for each split."""
    out.mkdir(parents=True)
    manifest: dict = {"task": task, "splits": {}}
    for split in SPLITS:
        source = benchmark / f"{split}.jsonl"
        records = read_records(source)
        x, y = training_arrays(records, task, split)
        groups = [
            r["group"] for r in records if r["split"] == split and _has_label(r, task)
        ]
        if not len(x) == len(y) == len(groups):
            raise ValueError(f"{split}: rows, labels and plates differ in length")
        target = out / f"{split}.npz"
        np.savez_compressed(target, x=x, y=y, groups=np.array(groups))
        manifest["splits"][split] = {
            "rows": len(x),
            "plates": len(set(groups)),
            "label_counts": np.bincount(y, minlength=2).tolist(),
            "nonfinite_values": int((~np.isfinite(x)).sum()),
            "source_sha256": _sha256(source),
            "npz_sha256": _sha256(target),
        }
    shared = set(np.load(out / "train.npz")["groups"].tolist()) & set(
        np.load(out / "validation.npz")["groups"].tolist()
    )
    if shared:
        raise ValueError(f"plates cross train and validation: {sorted(shared)}")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    """Export the rows named on the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--task",
        choices=("algorithm_selection", "image_qc"),
        default="algorithm_selection",
    )
    args = parser.parse_args()
    print(json.dumps(export(args.benchmark, args.out, args.task), indent=2))


if __name__ == "__main__":
    main()
