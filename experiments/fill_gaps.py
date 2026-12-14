"""Score more models on frozen panels so the summary table has fewer blanks.

Each stage reads a frozen panel (never changes it), adds the new models'
predictions that sit in a separate work directory, and writes one new metrics
file. Before it writes anything it checks itself:

* the models already scored on the panel must score exactly as they did, and
* when a panel already holds stored predictions for a new model (Aitslab),
  the new predictions must match them.

"""

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from experiments import lsfm_focus
from experiments.transfer import (
    TASKS,
    _read_probabilities,
    _validate_predictions,
    score_predictions,
)

SEGMENTATION = tuple(TASKS)
FOCUS = lsfm_focus.TASK
EXISTING = ("fixed", "lightgbm", "catboost")
KEV_ARMS = ("kev3", "heads-only")
TOLERANCE = 1e-5
SAME_SCORE = 1e-9
PRETRAINED, FINETUNED = "pretrained", "finetuned"
# TabICL's validation-selected model: fitted weights where validation kept them.
TABICL_FITTED_TASKS = (FOCUS, "algorithm_selection")


def _read(path: Path) -> dict[str, NDArray]:
    return _read_probabilities(path)


def _difference(
    left: dict[str, NDArray], right: dict[str, NDArray], label: str
) -> float:
    """Return the largest difference between two sets of predictions."""
    if left.keys() != right.keys():
        raise ValueError(f"{label}: different tasks")
    return max(float(np.abs(left[task] - right[task]).max()) for task in left)


def tabicl_arms(work: Path, tasks: tuple[str, ...]) -> dict[str, dict[str, NDArray]]:
    """Build TabICL's two arms from the pretrained and fine-tuned outputs."""
    folder = work / "tabicl"
    pretrained = _read(folder / f"{PRETRAINED}.npz")
    finetuned = _read(folder / f"{FINETUNED}.npz")
    selected = {
        task: (finetuned if task in TABICL_FITTED_TASKS else pretrained)[task]
        for task in tasks
    }
    return {
        "tabicl-pretrained": {task: pretrained[task] for task in tasks},
        "tabicl-validation-selected": selected,
    }


def compose(
    selected: dict[str, str],
    arms: dict[str, dict[str, NDArray]],
    tasks: tuple[str, ...],
) -> dict[str, NDArray]:
    """The validation-selected mix takes each task from the arm validation chose."""
    return {task: arms[selected[task]][task] for task in tasks}


def _stored(path: Path | None) -> dict[str, dict[str, NDArray]]:
    if path is None:
        return {}
    return {file.stem: _read(file) for file in sorted(path.glob("*.npz"))}


def _new_arms(work: Path, tasks: tuple[str, ...]) -> dict[str, dict[str, NDArray]]:
    arms: dict[str, dict[str, NDArray]] = {}
    for name in ("tabpfn", *KEV_ARMS):
        path = work / f"{name}.npz"
        if path.exists():
            values = _read(path)
            arms[name] = {task: values[task] for task in tasks}
    if (work / "tabicl").exists():
        arms.update(tabicl_arms(work, tasks))
    return arms


def _write(path: Path, value: object) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def chain(args: argparse.Namespace) -> None:
    """Score the new models on a segmentation panel and check the old scores."""
    rows = json.loads((args.panel / "oracle.json").read_text())
    stored_scores = json.loads((args.panel / "metrics.json").read_text())["results"]
    old = {name: _read(args.existing / f"{name}.npz") for name in EXISTING}
    new = _new_arms(args.work, SEGMENTATION)
    checks = {}
    for name, values in _stored(args.reference).items():
        if name in new:
            checks[name] = _difference(new[name], values, name)
    print("checks vs stored predictions:", json.dumps(checks), flush=True)
    unexplained = {
        name: worst
        for name, worst in checks.items()
        if worst > TOLERANCE and name not in args.tolerate
    }
    if unexplained:
        raise ValueError(f"new predictions differ from the stored ones: {unexplained}")
    selected = json.loads(args.selected.read_text())["selected_on_validation"]
    mix = compose(selected, old, SEGMENTATION)
    arms = {**old, **new, "composed": mix}
    for values in arms.values():
        _validate_predictions(values, len(rows))
    results = score_predictions(rows, arms)
    for name in EXISTING:
        before = stored_scores[name]["chain_mean_f1"]
        if abs(results[name]["chain_mean_f1"] - before) > SAME_SCORE:
            raise ValueError(f"{name} no longer scores as it did on this panel")
    kept = {name: score for name, score in results.items() if name not in EXISTING}
    _write(
        args.out,
        {
            "scope": "frozen chain panel, no fitting or selection",
            "checks_max_prediction_difference": checks,
            "known_differences": {
                n: w for n, w in checks.items() if n in args.tolerate
            },
            "existing_models_rescored_equal": list(EXISTING),
            "results": {**kept, "fixed": results["fixed"]},
        },
    )
    print(
        json.dumps(
            {name: round(score["chain_mean_f1"], 4) for name, score in results.items()}
        )
    )


def focus(args: argparse.Namespace) -> None:
    """Score the new models on the light-sheet focus panel."""
    panel = json.loads((args.panel / "panel.json").read_text())
    offsets = np.array([plane["offset_um"] for plane in panel["planes"]], dtype=float)
    labels = lsfm_focus.labels_at(offsets, panel["tolerance_um"])
    new = _new_arms(args.work, (FOCUS,))
    selected = json.loads(args.selected.read_text())["selected_on_validation"]
    old = {name: _read(args.panel / f"{name}.npz") for name in ("fixed", "lightgbm")}
    arms = {**old, **new, "composed": compose(selected, old, (FOCUS,))}
    for name, values in arms.items():
        probabilities = values[FOCUS]
        if probabilities.shape != (len(offsets), lsfm_focus.CLASS_COUNTS[FOCUS]):
            raise ValueError(f"{name}: focus probabilities cover the wrong planes")
        if not np.isfinite(probabilities).all():
            raise ValueError(f"{name}: non-finite focus probabilities")
    stats = {
        "models": {
            name: lsfm_focus.qc_metrics(labels, values[FOCUS])
            for name, values in arms.items()
        },
        "defocus_errors": {
            name: lsfm_focus.defocus_errors(values, offsets)
            for name, values in arms.items()
        },
    }
    before = json.loads(args.stored.read_text())["scores"]
    for name in ("fixed", "lightgbm"):
        again = stats["models"][name]["macro_f1"]
        if abs(again - before["models"][name]["macro_f1"]) > SAME_SCORE:
            raise ValueError(
                f"{name} no longer scores as it did on the light-sheet set"
            )
    kept = {
        key: {name: value for name, value in table.items() if name not in old}
        for key, table in stats.items()
    }
    _write(
        args.out,
        {
            "scope": "frozen light-sheet panel, no fitting or selection",
            "existing_models_rescored_equal": list(old),
            "scores": {**kept, "n": len(offsets)},
        },
    )
    print(
        json.dumps(
            {name: round(row["macro_f1"], 4) for name, row in stats["models"].items()}
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for name in ("chain", "focus"):
        stage = stages.add_parser(name)
        stage.add_argument("panel", type=Path, help="frozen panel (read only)")
        stage.add_argument("work", type=Path, help="new predictions")
        stage.add_argument("out", type=Path)
        stage.add_argument("--selected", type=Path, required=True)
        if name == "chain":
            stage.add_argument("--existing", type=Path, required=True)
            stage.add_argument("--reference", type=Path)
            stage.add_argument(
                "--tolerate",
                action="append",
                default=[],
                help="a model whose stored predictions are known to differ; "
                "the difference is still written to the output",
            )
        else:
            stage.add_argument("--stored", type=Path, required=True)
    args = parser.parse_args()
    {"chain": chain, "focus": focus}[args.stage](args)


if __name__ == "__main__":
    main()
