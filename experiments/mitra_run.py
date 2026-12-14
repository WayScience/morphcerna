"""Fit Mitra-v2 on the pilot with the shipped recipe and score the frozen panels."""

import json
import os
import time
from pathlib import Path

import numpy as np

from experiments.foundation_arms import _json_write, _panel_inputs

_PANEL_ROOTS = {
    "kromp": "independent-panel.jjWUUNsN/connected-panel",
    "bbbc038": "bbbc038-panel.rPS59j7k/panel",
    "helacytonuc": "helacytonuc-panel.wtwSeUpT/panel",
    "lsfm": "lsfm-focus.sLO12faE/panel",
}
CHAIN_TASKS = ("algorithm_selection", "parameter_configuration")
TASKS = (*CHAIN_TASKS, "image_qc")


def _impute(x: np.ndarray) -> np.ndarray:
    """Impute non-finite entries with the column medians."""
    medians = np.nanmedian(np.where(np.isfinite(x), x, np.nan), axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    return np.where(np.isfinite(x), x, medians)


def panels() -> dict[str, Path]:
    """Resolve the frozen panel directories under the staged morphcerna home."""
    root = Path(os.environ["MORPHCERNA_HOME"])
    return {name: root / relative for name, relative in _PANEL_ROOTS.items()}


def _load(task: str) -> tuple[np.ndarray, np.ndarray]:
    source = Path(os.environ["BENCHMARK_MODELS"]) / "tabpfn" / task / "context.npz"
    with np.load(source, allow_pickle=False) as context:
        return context["x"], context["y"]


def _probabilities(model, x: np.ndarray) -> np.ndarray:  # noqa: ANN001
    return np.asarray(model.predict_proba(_impute(x)), dtype=np.float64)


def main() -> None:
    from mitra_finetune import MitraFinetune  # ty: ignore[import-not-found]

    scored = panels()
    scores = {name: {} for name in scored}
    for task in TASKS:
        x_train, y_train = _load(task)
        started = time.monotonic()
        model = MitraFinetune(checkpoint_dir="mitra-checkpoint", time_limit=900)
        model.fit(_impute(x_train), y_train.astype(np.int64))
        summary = {
            "task": task,
            "rows": len(y_train),
            "fine_tune_seconds": round(time.monotonic() - started, 1),
        }
        print(json.dumps(summary), flush=True)
        for name, run in scored.items():
            if task == "image_qc":
                if name == "lsfm":
                    _focus_arm(run, model, scores[name])
                continue
            if name == "lsfm":
                continue
            inputs = _panel_inputs(run)
            if task in inputs:
                scores[name][task] = _probabilities(model, inputs[task])
        for name in ("kromp", "bbbc038", "helacytonuc"):
            path = scored[name] / "mitra.npz"
            if set(scores[name]) == set(CHAIN_TASKS) and not path.exists():
                with path.open("xb") as stream:
                    np.savez_compressed(stream, **scores[name])
    for name in ("kromp", "bbbc038", "helacytonuc"):
        _score_chain(scored[name])
    _focus_score(scored["lsfm"])


def _focus_arm(run: Path, model, scores: dict) -> None:  # noqa: ANN001
    with np.load(run / "inputs.npz", allow_pickle=False) as data:
        inputs = data["image_qc"]
    scores["image_qc"] = _probabilities(model, inputs)
    with (run / "mitra.npz").open("xb") as stream:
        np.savez_compressed(stream, image_qc=scores["image_qc"])


def _score_chain(run: Path) -> None:
    from experiments.transfer import _read_probabilities, score_predictions

    rows = json.loads((run / "oracle.json").read_text())
    predictions = {"fixed": _read_probabilities(run / "fixed.npz")}
    predictions["mitra"] = _read_probabilities(run / "mitra.npz")
    results = score_predictions(rows, predictions)
    _json_write(
        run / "mitra-metrics.json",
        {
            "scope": (
                "frozen chain panel; Mitra-v2 fitted on the pilot with the"
                " shipped recipe capped at 900 s on CPU (disclosed deviation"
                " from the GPU recipe); no panel refit"
            ),
            "results": results,
        },
    )
    print(run.parent.name, round(results["mitra"]["chain_mean_f1"], 4), flush=True)


def _focus_score(run: Path) -> None:
    from experiments import lsfm_focus
    from experiments.transfer import _read_probabilities

    panel = json.loads((run / "panel.json").read_text())
    offsets = np.array([plane["offset_um"] for plane in panel["planes"]], dtype=float)
    labels = lsfm_focus.labels_at(offsets, panel["tolerance_um"])
    arms = {"fixed": _read_probabilities(run / "fixed.npz")}
    arms["mitra"] = _read_probabilities(run / "mitra.npz")
    stats = {
        "models": {
            arm: lsfm_focus.qc_metrics(labels, values[lsfm_focus.TASK])
            for arm, values in arms.items()
        },
        "defocus_errors": {
            arm: lsfm_focus.defocus_errors(values, offsets)
            for arm, values in arms.items()
        },
        "in_focus_planes": int((labels == 0).sum()),
        "n": len(offsets),
    }
    _json_write(
        run / "mitra-metrics.json",
        {
            "scope": "frozen light-sheet panel; Mitra-v2 fitted on the pilot as above",
            "scores": stats,
        },
    )
    print("lsfm", round(stats["models"]["mitra"]["macro_f1"], 4), flush=True)


if __name__ == "__main__":
    main()
