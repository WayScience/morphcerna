"""Apply frozen corrections to the previously scored Aitslab segmentation panel."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.pointer_residual import ARMS, apply_frozen
from experiments.transfer import (
    TASKS,
    _validate_predictions,
    _verify,
    score_predictions,
    verify_predictions,
)
from experiments.verify_comparison import _paired
from morphcerna.datasets import sha256
from morphcerna.experiment import ALGORITHMS, feature_vector


def run(panel: Path, artifact: Path, digest: str, out: Path) -> None:
    """Freeze new probabilities before reading the existing reference scores."""
    if sha256(artifact) != digest:
        raise ValueError("correction artifact hash differs")
    model = json.loads(artifact.read_text())["models"]
    manifest = json.loads((panel / "panel.json").read_text())
    if sha256(panel / "inputs.npz") != manifest["input_sha256"]:
        raise ValueError("panel input hash differs")
    fields = manifest["fields"]
    vectors = [feature_vector(field["features"]) for field in fields]
    with np.load(panel / "inputs.npz", allow_pickle=False) as bundle:
        x = {task: bundle[task] for task in TASKS}
    np.testing.assert_array_equal(x["algorithm_selection"], vectors)
    np.testing.assert_array_equal(
        x["parameter_configuration"],
        [[*v, float(i)] for v in vectors for i in range(len(ALGORITHMS))],
    )
    prior_path = panel / "predictions/kev-pointer.npz"
    prior_digest = sha256(prior_path)
    pred_hashes = json.loads((panel / "prediction-hashes.json").read_text())
    if prior_digest != pred_hashes["kev-pointer"]:
        raise ValueError("original Kev prediction hash differs")
    with np.load(prior_path, allow_pickle=False) as bundle:
        prior = {task: bundle[task] for task in bundle.files}
    _validate_predictions(prior, len(fields))
    outputs = {arm: apply_frozen(model[arm], x, prior) for arm in ARMS}
    out.mkdir()
    for arm, values in outputs.items():
        _validate_predictions(values, len(fields))
        with (out / f"{arm}.npz").open("xb") as stream:
            np.savez_compressed(
                stream,
                algorithm_selection=values["algorithm_selection"],
                parameter_configuration=values["parameter_configuration"],
            )
    frozen = {
        "correction_sha256": digest,
        "input_sha256": manifest["input_sha256"],
        "panel_sha256": sha256(panel / "panel.json"),
        "original_kev_sha256": prior_digest,
        "prediction_sha256": {arm: sha256(out / f"{arm}.npz") for arm in ARMS},
    }
    _write(out / "prediction-receipt.json", frozen)
    _score(panel, fields, out, pred_hashes, frozen)


def _write(path: Path, value: dict) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _score(
    panel: Path, fields: list[dict], out: Path, hashes: dict, frozen: dict
) -> None:
    reference = {arm: panel / "predictions" / f"{arm}.npz" for arm in hashes}
    _verify(panel, reference)
    rows = json.loads((panel / "oracle.json").read_text())
    keys = ("image_id", "group")
    if [[r[k] for k in keys] for r in rows] != [[r[k] for k in keys] for r in fields]:
        raise ValueError("frozen input order differs from reference rows")
    base_scores = verify_predictions(reference, hashes)
    new_scores = verify_predictions(
        {arm: out / f"{arm}.npz" for arm in ARMS}, frozen["prediction_sha256"]
    )
    metrics = score_predictions(rows, base_scores | new_scores)
    pairs = {}
    for arm in ARMS:
        comparisons = {}
        for baseline in ("fixed", "kev-pointer", *ARMS):
            if arm == baseline:
                continue
            score = metrics[arm].copy()
            comparisons[baseline] = _paired(score, metrics[baseline]) | {
                "delta": score["paired_delta_vs_fixed"],
                "ci95": score["paired_delta_ci95_grouped"],
            }
        pairs[arm] = comparisons
    _write(
        out / "metrics.json",
        {
            "scope": (
                "previously scored external segmentation panel; "
                "no refit or focus labels"
            ),
            "oracle_sha256": sha256(panel / "oracle.json"),
            "results": metrics,
            "paired": pairs,
        },
    )


def main() -> None:
    """Run a no-refit transfer comparison on frozen input and model artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.panel, args.artifact, args.sha256, args.output)


if __name__ == "__main__":
    main()
