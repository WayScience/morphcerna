"""Score the Mitra-v2 arm predictions already written to the frozen panels."""

import json
import os
from pathlib import Path

import numpy as np

from experiments.foundation_arms import _json_write
from experiments.transfer import _read_probabilities, score_predictions

_PANEL_ROOTS = {
    "kromp": "independent-panel.jjWUUNsN/connected-panel",
    "bbbc038": "bbbc038-panel.rPS59j7k/panel",
    "helacytonuc": "helacytonuc-panel.wtwSeUpT/panel",
    "lsfm": "lsfm-focus.sLO12faE/panel",
}


def run(home: Path) -> None:
    from experiments import lsfm_focus

    root = home
    chain = {
        name: root / relative
        for name, relative in _PANEL_ROOTS.items()
        if name != "lsfm"
    }
    for name, run_dir in chain.items():
        predictions = {"fixed": _read_probabilities(run_dir / "fixed.npz")}
        predictions["mitra"] = _read_probabilities(run_dir / "mitra.npz")
        rows = json.loads((run_dir / "oracle.json").read_text())
        results = score_predictions(rows, predictions)
        _json_write(
            run_dir / "mitra-metrics.json",
            {
                "scope": (
                    "frozen chain panel; Mitra-v2 fitted on the pilot with the"
                    " shipped recipe capped at 900 s on CPU (disclosed deviation"
                    " from the GPU recipe); no panel refit"
                ),
                "results": results,
            },
        )
        print(name, round(results["mitra"]["chain_mean_f1"], 4), flush=True)
    run_dir = root / _PANEL_ROOTS["lsfm"]
    panel = json.loads((run_dir / "panel.json").read_text())
    offsets = np.array([plane["offset_um"] for plane in panel["planes"]], dtype=float)
    labels = lsfm_focus.labels_at(offsets, panel["tolerance_um"])
    arms = {"fixed": _read_probabilities(run_dir / "fixed.npz")}
    arms["mitra"] = _read_probabilities(run_dir / "mitra.npz")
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
        run_dir / "mitra-metrics.json",
        {
            "scope": "frozen light-sheet panel; Mitra-v2 fitted on the pilot as above",
            "scores": stats,
        },
    )
    print("lsfm", round(stats["models"]["mitra"]["macro_f1"], 4), flush=True)


if __name__ == "__main__":
    run(Path(os.environ["MORPHCERNA_HOME"]))
