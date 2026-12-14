"""Score the shipped Bespoke Nimble selector on the frozen HeLaCytoNuc panel.

Nimble was served frozen (no fitting) and asked, per field, which of four
labelled choices to run. The panel only has two algorithms, so the four choice
probabilities are summed within each algorithm. Nimble does not choose
parameters, so the parameter step reuses the fixed recipe's probabilities.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from experiments.transfer import (
    _read_probabilities,
    _validate_predictions,
    score_predictions,
)
from morphcerna.experiment import ALGORITHMS


def algorithm_probabilities(requests: dict[str, dict], count: int) -> NDArray:
    """Fold Nimble's per-choice probabilities into one row per field."""
    if len(requests) != count:
        raise ValueError(f"expected {count} Nimble answers, got {len(requests)}")
    out = np.zeros((count, len(ALGORITHMS)))
    for position in range(count):
        item = requests[str(position)]
        if item["row"] != position:
            raise ValueError(f"Nimble answer out of order at row {position}")
        choices = item["response"]["answers"]["decision"]["probabilities"]
        for label, value in choices.items():
            algorithm = _algorithm_of(label)
            out[position, ALGORITHMS.index(algorithm)] += value
    return out / out.sum(axis=1, keepdims=True)


def _algorithm_of(label: str) -> str:
    """Map a choice label to an algorithm, dropping any trailing variant."""
    for candidate in (label, label.rsplit("-", 1)[0]):
        algorithm = candidate.replace("-", "_")
        if algorithm in ALGORITHMS:
            return algorithm
    raise ValueError(f"unknown Nimble choice: {label}")


def score(args: argparse.Namespace) -> None:
    """Write <arm>.npz and <arm>-metrics.json beside the frozen panel."""
    run: Path = args.panel
    rows = json.loads((run / "oracle.json").read_text())
    answers = json.loads(args.answers.read_text())
    fixed = _read_probabilities(run / "fixed.npz")
    nimble = {
        "algorithm_selection": algorithm_probabilities(answers["requests"], len(rows)),
        "parameter_configuration": fixed["parameter_configuration"],
    }
    _validate_predictions(nimble, len(rows))
    with (run / f"{args.arm}.npz").open("xb") as stream:
        np.savez_compressed(
            stream,
            algorithm_selection=nimble["algorithm_selection"],
            parameter_configuration=nimble["parameter_configuration"],
        )
    results = score_predictions(rows, {"fixed": fixed, args.arm: nimble})
    with (run / f"{args.arm}-metrics.json").open("x") as stream:
        json.dump(
            {
                "scope": args.scope,
                "model_revision": answers["model_revision"],
                "results": results,
            },
            stream,
            indent=2,
            allow_nan=False,
        )
    print(
        json.dumps(
            {arm: round(s["chain_mean_f1"], 4) for arm, s in results.items()},
            indent=2,
        )
    )


def main() -> None:
    """Run the scorer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("answers", type=Path)
    parser.add_argument("--arm", default="nimble")
    parser.add_argument(
        "--scope",
        default=(
            "frozen chain panel; shipped Bespoke-Nimble-9B-v3, no fit; algorithm "
            "from Nimble (choice probabilities summed per algorithm), parameters "
            "from the fixed recipe"
        ),
    )
    score(parser.parse_args())


if __name__ == "__main__":
    main()
