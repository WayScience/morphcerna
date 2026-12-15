"""Refit Mitra-v2 on the pilot and score the pilot test fields and Aitslab.

The first Mitra run scored the external panels but did not save the fitted
model. This run refits with the same recipe and settings, then:

* scores the pilot test fields and the Aitslab panel, and
* predicts the Kromp panel again and compares it with the first run's saved
  predictions, so the report can say whether the refit matches the first fit.
"""

import json
import os
import time
from pathlib import Path

import numpy as np

from experiments.foundation_arms import _json_write, _panel_inputs
from experiments.mitra_run import CHAIN_TASKS, TASKS, _impute, _load, _probabilities
from experiments.pilot_arms import SEG, _write, pilot_test_records, score_arms
from experiments.transfer import _read_probabilities, score_predictions

SCOPE = (
    "Mitra-v2 refitted on the pilot with the shipped recipe, capped at 900 s on "
    "CPU (disclosed deviation from the GPU recipe); no refit on the scored data"
)


def main() -> None:
    from mitra_finetune import MitraFinetune  # ty: ignore[import-not-found]

    bench = Path(os.environ["BENCHMARK_DIR"])
    aits = Path(os.environ["AITS_PANEL"])
    kromp = Path(os.environ["KROMP_PANEL"])
    out = Path(os.environ["OUT_DIR"])
    out.mkdir(parents=True)
    _, pilot_inputs = pilot_test_records(bench)
    aits_inputs = _panel_inputs(aits)
    kromp_inputs = _panel_inputs(kromp)
    pilot, panel, again = {}, {}, {}
    for task in TASKS:
        x_train, y_train = _load(task)
        started = time.monotonic()
        model = MitraFinetune(checkpoint_dir="mitra-checkpoint", time_limit=900)
        model.fit(_impute(x_train), y_train.astype(np.int64))
        print(
            json.dumps(
                {
                    "task": task,
                    "rows": len(y_train),
                    "fine_tune_seconds": round(time.monotonic() - started, 1),
                }
            ),
            flush=True,
        )
        pilot[task] = _probabilities(model, pilot_inputs[task])
        if task in CHAIN_TASKS:
            panel[task] = _probabilities(model, aits_inputs[task])
            again[task] = _probabilities(model, kromp_inputs[task])
    results = score_arms(bench, {"mitra": pilot})
    _write(out / "pilot-mitra-metrics.json", bench, SCOPE, results)
    rows = json.loads((aits / "oracle.json").read_text())
    scored = score_predictions(
        rows, {"fixed": _read_probabilities(aits / "fixed.npz"), "mitra": panel}
    )
    _json_write(out / "aits-mitra-metrics.json", {"scope": SCOPE, "results": scored})
    first = _read_probabilities(kromp / "mitra.npz")
    comparison = {
        task: {
            "max_abs_difference": float(np.abs(first[task] - again[task]).max()),
            "same_choice_share": float(
                (first[task].argmax(axis=1) == again[task].argmax(axis=1)).mean()
            ),
        }
        for task in CHAIN_TASKS
    }
    _json_write(out / "refit-check.json", {"panel": "kromp", "tasks": comparison})
    print(json.dumps(comparison), flush=True)
    print(
        json.dumps(
            {
                "pilot_chain_f1": round(results["mitra"][SEG]["chain_mean_f1"], 4),
                "aitslab_chain_f1": round(scored["mitra"]["chain_mean_f1"], 4),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
