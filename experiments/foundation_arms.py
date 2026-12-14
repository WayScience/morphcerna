"""Fit tabular foundation arms on the pilot and score them on frozen panels.

Four additional decision-model comparisons trained on the pilot with the same
splits, rows, and 11 measurement features as every other arm: TabDPT
(in-context, pretrained on real tabular data), RealMLP and TabM (pytabkit),
and Mitra-v2 (autogluon checkpoint; separate GPU job runs the shipped
fine-tune recipe). External panels stay frozen: each panel dir keeps its
inputs.npz checksum and its original predictions; this module adds new arm
files and a sidecar metrics file rather than touching existing evidence.
"""

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from experiments.transfer import (
    _read_probabilities,
    _validate_predictions,
    score_predictions,
)

ARMS: dict[str, str] = {
    "tabdpt": "TabDPT 1.3 (in-context, real-tabular pretraining)",
    "realmlp": "RealMLP TD (pytabkit)",
    "tabm": "TabM (pytabkit)",
}
TASKS = ("algorithm_selection", "parameter_configuration")
FOCUS_TASK = "image_qc"


def _fit_estimator(
    family: str, x: NDArray, y: NDArray, seed: int, device: str
) -> object:
    """Return the shipped estimator fitted on the pilot train rows."""
    if family == "tabdpt":
        from tabdpt import TabDPTClassifier  # ty: ignore[import-not-found]

        model = TabDPTClassifier(device=device, use_flash=False, compile=False)
        model.fit(x, y.astype(np.int64))
        return model
    if family == "realmlp":
        from pytabkit import RealMLP_TD_Classifier  # ty: ignore[import-not-found]

        model = RealMLP_TD_Classifier(random_state=seed, device=device)
        model.fit(x, y.astype(np.int64))
        return model
    if family == "tabm":
        from pytabkit import TabM_D_Classifier  # ty: ignore[import-not-found]

        model = TabM_D_Classifier(random_state=seed, device=device)
        model.fit(x, y.astype(np.int64))
        return model
    raise ValueError(f"unsupported family {family}")


def fit(args: Any) -> None:  # noqa: ANN401
    """Fit every arm on the exact context rows the existing models used."""
    output = args.dest / "models" / "foundation"
    for family in ARMS:
        for task in (*TASKS, FOCUS_TASK):
            source = args.models / "tabpfn" / task / "context.npz"
            with np.load(source, allow_pickle=False) as context:
                x_train, y_train = context["x"], context["y"]
            classes = sorted({int(value) for value in y_train})
            rows_count = len(y_train)
            print(
                f"fitting {family}/{task} rows={rows_count} classes={classes}",
                flush=True,
            )
            path = output / family / task
            path.mkdir(parents=True, exist_ok=True)
            artifact = path / "estimator.pkl"
            if artifact.exists():
                print(f"reusing {family}/{task}", flush=True)
                continue
            model = _fit_estimator(family, x_train, y_train, args.seed, args.device)
            with artifact.open("xb") as stream:
                pickle.dump(model, stream)


def _panel_inputs(run: Path) -> dict[str, NDArray]:
    panel = json.loads((run / "panel.json").read_text())
    digest = panel.get("input_sha256", panel.get("inputs_sha256"))
    from morphcerna.datasets import sha256

    if sha256(run / "inputs.npz") != digest:
        raise ValueError("frozen panel inputs differ from panel.json")
    with np.load(run / "inputs.npz", allow_pickle=False) as data:
        inputs = {key: data[key] for key in data.files}
    return inputs


def predict(args: Any) -> None:  # noqa: ANN401
    """Predict a frozen chain panel (frozen inputs; no refit, no oracle peek)."""
    run = args.panel
    inputs = _panel_inputs(run)
    if tuple(inputs) != TASKS:
        raise ValueError("chain panel needs algorithm + configuration inputs")
    medians = {
        task: np.nanmedian(np.where(np.isfinite(matrix), matrix, np.nan), axis=0)
        for task, matrix in inputs.items()
    }
    for family in ARMS:
        scores = {}
        for task, matrix in inputs.items():
            source = args.dest / f"models/foundation/{family}/{task}/estimator.pkl"
            with source.open("rb") as stream:
                model = pickle.load(stream)
            x = np.where(np.isfinite(matrix), matrix, medians[task])
            scores[task] = np.asarray(model.predict_proba(x), dtype=np.float64)
        _validate_predictions(scores, len(inputs["algorithm_selection"]))
        with (run / f"{family}.npz").open("xb") as stream:
            np.savez_compressed(
                stream,
                algorithm_selection=scores["algorithm_selection"],
                parameter_configuration=scores["parameter_configuration"],
            )
    rows = json.loads((run / "oracle.json").read_text())
    predictions = {"fixed": _read_probabilities(run / "fixed.npz")}
    for family in ARMS:
        predictions[family] = _read_probabilities(run / f"{family}.npz")
    results = score_predictions(rows, predictions)
    _json_write(
        run / "foundation-metrics.json",
        {
            "scope": "frozen chain panel, foundation arms, no refit",
            "results": results,
        },
    )
    summary = {arm: round(score["chain_mean_f1"], 4) for arm, score in results.items()}
    print(json.dumps(summary, indent=2))


def focus_predict(args: Any) -> None:  # noqa: ANN401
    """Predict the frozen LSFM z-sweep focus panel and score with its machinery."""
    run = args.panel
    panel = json.loads((run / "panel.json").read_text())
    with np.load(run / "inputs.npz", allow_pickle=False) as data:
        x = data["image_qc"]
    if x.shape[0] != len(panel["planes"]):
        raise ValueError("focus panel rows differ")
    median = np.nanmedian(np.where(np.isfinite(x), x, np.nan), axis=0)
    for family in ARMS:
        source = args.dest / f"models/foundation/{family}/image_qc/estimator.pkl"
        with source.open("rb") as stream:
            model = pickle.load(stream)
        scores = np.asarray(
            model.predict_proba(np.where(np.isfinite(x), x, median)), dtype=np.float64
        )
        if scores.shape != (len(x), 2) or not np.isfinite(scores).all():
            raise ValueError(f"bad focus probabilities: {family}")
        scores = scores / np.clip(scores.sum(axis=1, keepdims=True), 1e-9, None)
        with (run / f"{family}.npz").open("xb") as stream:
            np.savez_compressed(stream, image_qc=scores)
    from experiments import lsfm_focus

    offsets = np.array([plane["offset_um"] for plane in panel["planes"]], dtype=float)
    y = lsfm_focus.labels_at(offsets, panel["tolerance_um"])
    arms = {"fixed": _read_probabilities(run / "fixed.npz")}
    for family in ARMS:
        values = _read_probabilities(run / f"{family}.npz")
        arms[family] = {lsfm_focus.TASK: values[lsfm_focus.TASK]}
    stats = {
        "models": {
            arm: lsfm_focus.qc_metrics(y, values[lsfm_focus.TASK])
            for arm, values in arms.items()
        },
        "defocus_errors": {
            arm: lsfm_focus.defocus_errors(values, offsets)
            for arm, values in arms.items()
        },
        "in_focus_planes": int((y == 0).sum()),
        "n": len(offsets),
    }
    _json_write(
        run / "foundation-metrics.json",
        {
            "scope": (
                "frozen light-sheet panel, foundation arms, no fitting or selection"
            ),
            "scores": stats,
        },
    )
    focus_summary = {
        arm: round(row["macro_f1"], 4) for arm, row in stats["models"].items()
    }
    print(json.dumps(focus_summary, indent=2))


def _json_write(path: Path, value: object) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    fit_parser = sub.add_parser("fit")
    fit_parser.add_argument("dest", type=Path)
    fit_parser.add_argument("--models", type=Path, required=True)
    fit_parser.add_argument("--seed", type=int, default=237)
    fit_parser.add_argument("--device", default="cpu")
    predict_parser = sub.add_parser("predict")
    predict_parser.add_argument("dest", type=Path)
    predict_parser.add_argument("panel", type=Path)
    focus_parser = sub.add_parser("focus-predict")
    focus_parser.add_argument("dest", type=Path)
    focus_parser.add_argument("panel", type=Path)
    args = parser.parse_args()
    {"fit": fit, "predict": predict, "focus-predict": focus_predict}[args.stage](args)


if __name__ == "__main__":
    main()
