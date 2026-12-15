"""Compare freshly loaded pointer heads with frozen pilot baselines."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.benchmark import _matrices
from experiments.pointer_tuning import _rows, _scores
from experiments.verify_comparison import (
    _focus_paired,
    _paired,
    _probabilities,
    _require_match,
)


def verify(split: str, rows_path: Path, run: Path, pilot: Path) -> dict:
    """Recompute metrics and verify fresh validation predictions against the fit."""
    rows = _rows(rows_path, split)
    fit = json.loads((run / "fit/fit.json").read_text())
    counts = {task: len(x) for task, (x, _) in _matrices(rows).items()}
    outputs = {
        arm: _probabilities(run / split / f"{arm}.npz", counts)
        for arm in ("original", "hard", "utility")
    }
    scores = {arm: _scores(rows, split, values) for arm, values in outputs.items()}
    if split == "validation":
        _require_match(scores["original"], fit["validation"]["original"][0], "original")
        for arm, selection in fit["selected"].items():
            if epoch := selection["epoch"]:
                saved = _probabilities(run / "fit" / f"{arm}-epoch{epoch}.npz", counts)
                for task, expected in saved.items():
                    np.testing.assert_array_equal(outputs[arm][task], expected)
            else:
                for task, expected in outputs["original"].items():
                    np.testing.assert_array_equal(outputs[arm][task], expected)
    reference = json.loads((pilot / "metrics.json").read_text())[split]
    traditional = {
        k: _scores(
            rows,
            split,
            _probabilities(pilot / "predictions" / f"{k}-{split}.npz", counts),
        )
        for k in ("fixed", "lightgbm", "catboost", "tabpfn", "kev3")
    }
    for key, score in traditional.items():
        for field, task, metric in (
            ("focus", "BBBC006v1", "macro_f1"),
            ("segmentation", "BBBC039v1", "chain_mean_f1"),
        ):
            expected = reference[key][task]
            section = expected["overall"] if field == "focus" else expected
            _require_match(score[field][metric], section[metric], key)
    pairs = {}
    for arm in ("hard", "utility"):
        seg = scores[arm]["segmentation"].copy()
        record = _paired(seg, scores["original"]["segmentation"])
        record.update(
            delta=seg["paired_delta_vs_fixed"], ci95=seg["paired_delta_ci95_grouped"]
        )
        focus = _focus_paired(
            rows, outputs[arm]["image_qc"], outputs["original"]["image_qc"]
        )
        pairs[arm] = {"focus": focus, "segmentation": record}
    return {
        "scope": (
            "validation, used for selection"
            if split == "validation"
            else "previously exposed test, diagnostic only"
        ),
        "pointer": scores,
        "traditional_and_kev_prototype": traditional,
        "paired_vs_original": pairs,
    }


def main() -> None:
    """Write metrics beside the verified prediction files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("validation", "test"))
    for name in ("rows", "run", "pilot"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = verify(args.split, args.rows, args.run, args.pilot)
    with (args.run / args.split / "metrics.json").open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(
        f"Verified {args.split} pointer outputs against frozen pilot baselines",
        flush=True,
    )


if __name__ == "__main__":
    main()
