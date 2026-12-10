"""Read the TabICL comparisons on the already exposed pilot without refitting."""

import argparse
import json
from pathlib import Path

from experiments.benchmark import _matrices, _metrics, _paths
from experiments.verify_comparison import _focus_paired, _paired, _probabilities
from morphcerna.datasets import sha256


def compare(pilot: Path, run: Path) -> dict:
    """Validate saved probabilities and pair each new arm against the fixed recipe."""
    source = json.loads((pilot / "metrics.json").read_text())
    test = _paths(pilot, "test")
    test_hash = source["split_audit"]["tables"]["test"]["sha256"]
    if sha256(pilot / "test.jsonl") != test_hash:
        raise ValueError("test table does not match pilot")
    counts = {task: len(x) for task, (x, _) in _matrices(test).items()}
    fixed = _probabilities(pilot / "predictions" / "fixed-test.npz", counts)
    baseline = _metrics(test, fixed)["BBBC039v1"]
    output = {}
    for variant in ("pretrained", "finetuned"):
        scores = _probabilities(run / "test" / f"{variant}.npz", counts)
        results = _metrics(test, scores)
        fit = {
            task: json.loads((run / "fitted" / task / "receipt.json").read_text())
            for task in scores
        }
        output[variant] = {
            "scores": results,
            "paired_focus": _focus_paired(test, scores["image_qc"], fixed["image_qc"]),
            "paired_segmentation": _paired(results["BBBC039v1"], baseline),
            "best_checkpoint_changed": {
                task: receipt["files"]["best.ckpt"]["changed_tensors"]
                for task, receipt in fit.items()
            }
            if variant == "finetuned"
            else None,
        }
    return {
        "scope": "previously exposed pilot",
        "test_sha256": test_hash,
        "variants": output,
    }


def main() -> None:
    """Save a comparison receipt from copies of the validated outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = compare(args.pilot, args.run)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print("Verified both TabICLv2 arms on the exposed pilot")


if __name__ == "__main__":
    main()
