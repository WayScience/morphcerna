"""Run shipped cp-anywhere AutoSegment as a frozen-decision baseline.

Baseline semantics, faithful to the shipped 0.0.7 selectors: the
``classical`` pipeline, the default 16-trial random search over the
classical parameter space, the default scoring rule, seed 42, tuning and
held-outs split by alternating sorted image IDs. The only disclosed
departure is the image-quality gate: no panel here has a calibrated QC
profile, so the gate uses deliberately permissive bounds (every metric in
[0, large]) instead of invented thresholds; the run therefore measures
AutoSegment's selector, not its gate. Nuclei labels are scored with the
same one-to-one IoU instance F1 every other arm uses, and images are
reported with their decision coverage.
"""

import argparse
import json
import resource
from importlib import import_module
from pathlib import Path
from time import perf_counter

import numpy as np
from cp_anywhere.autosegment import auto
from cp_anywhere.quality import QcCriterion, QcProfile

from experiments.pointer_residual import _write_json
from morphcerna.segmentation import instance_f1

SEED = 42
TRIALS = 16
FAR = 1e9


def _permissive_profile() -> QcProfile:
    """A gate that keeps every image: disclosed, not invented thresholds."""
    return QcProfile.from_criteria(
        name="morphcerna-permissive-autosegment-gate",
        version="0.1",
        criteria=(
            QcCriterion(
                channel="nuclei",
                metric="FocusScore",
                minimum=0.0,
                maximum=FAR,
            ),
        ),
        source="morphcerna experiments/autosegment_baseline.py",
    )


_FIELD_RUNNERS = {
    "experiments.transfer": "aits_fields",
    "experiments.bbbc038_transfer": "dsb_fields",
    "experiments.helacytonuc_transfer": "fields",
    "experiments.kromp_transfer": "kromp_fields",
}


def _run_panel(
    module_name: str,
    archive: Path,
    expected: str,
    out: Path,
    *,
    with_channel: str | None = None,
) -> dict:
    module = import_module(module_name)
    fields = list(
        getattr(module, _FIELD_RUNNERS[module_name])(
            archive, expected=expected, with_masks=True
        )
    )
    images = {
        field.image_id: {
            (with_channel or "nuclei"): field.pixels,
            "cells": field.pixels,
        }
        for field in fields
    }
    started = perf_counter()
    result = auto(
        images,
        channels={"nuclei": with_channel or "nuclei", "cells": "cells"},
        quality_profile=_permissive_profile(),
        pipelines=("classical",),
        seed=SEED,
        trials=TRIALS,
        review_mode="optional",
    )
    elapsed = perf_counter() - started
    applied = result.segment(images)
    per_field = {}
    for field in fields:
        if field.image_id in applied and field.mask is not None:
            score = instance_f1(field.mask, applied[field.image_id].nuclei)
            per_field[field.image_id] = score
    values = list(per_field.values())
    mean_f1 = float(np.mean(values)) if values else None
    accepted = list(result.stage0.accepted)
    rejected = list(result.stage0.rejected)
    payload = {
        "baseline": "cp-anywhere AutoSegment (shipped classical selector)",
        "module": module_name,
        "seed": SEED,
        "trials": TRIALS,
        "selected_pipeline": result.selected_pipeline_name,
        "selected_parameters": dict(result.selected_parameters or {}),
        "candidate_scores": {
            name: trial.score for name, trial in result.candidates.items()
        },
        "stage0": {
            "profile": [result.stage0.profile_name, result.stage0.profile_version],
            "accepted": len(accepted),
            "rejected": len(rejected),
            "review": len(list(result.stage0.review)),
        },
        "elapsed_seconds": elapsed,
        "mean_instance_f1": mean_f1,
        "n_scored": len(values),
        "decision_coverage": len(values) / len(fields) if fields else 0.0,
        "min_instance_f1": float(np.min(values)) if values else None,
        "instance_f1": per_field,
        "cp_anywhere_version": result.cp_anywhere_version,
        "peak_memory_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "autosegment.json", payload)
    return payload


PANEL_MODULES = (
    "experiments.transfer",
    "experiments.bbbc038_transfer",
    "experiments.helacytonuc_transfer",
    "experiments.kromp_transfer",
)


def _run_pilot(benchmark: Path, data: Path, out: Path) -> dict:
    """Score AutoSegment on the pilot's frozen segmentation test fields."""
    import sys

    sys.path.insert(0, str(benchmark.parent.parent))
    from morphcerna.datasets import bbbc039
    from morphcerna.segmentation import instance_f1

    rows = [
        line
        for path in sorted(benchmark.glob("*.jsonl"))
        for line in path.open().read().splitlines()
    ]
    fields = list(bbbc039(data, "test"))
    wanted = {
        record["image_id"]
        for record in map(json.loads, rows)
        if record["dataset"] == "BBBC039v1"
    }
    if {field.image_id for field in fields} != wanted or not wanted:
        raise ValueError("pilot test fields differ from the frozen benchmark table")
    images = {
        field.image_id: {"nuclei": field.pixels, "cells": field.pixels}
        for field in fields
    }
    started = perf_counter()
    result = auto(
        images,
        channels={"nuclei": "nuclei", "cells": "cells"},
        quality_profile=_permissive_profile(),
        pipelines=("classical",),
        seed=SEED,
        trials=TRIALS,
        review_mode="optional",
    )
    elapsed = perf_counter() - started
    applied = result.segment(images)
    per_field = {
        field.image_id: instance_f1(field.mask, applied[field.image_id].nuclei)
        for field in fields
        if field.image_id in applied and field.mask is not None
    }
    values = list(per_field.values())
    payload = {
        "baseline": "cp-anywhere AutoSegment (shipped classical selector)",
        "module": "morphcerna pilot BBBC039v1 test fields",
        "seed": SEED,
        "trials": TRIALS,
        "selected_pipeline": result.selected_pipeline_name,
        "selected_parameters": dict(result.selected_parameters or {}),
        "candidate_scores": {
            name: trial.score for name, trial in result.candidates.items()
        },
        "stage0": {
            "profile": [result.stage0.profile_name, result.stage0.profile_version],
            "accepted": len(list(result.stage0.accepted)),
            "rejected": len(list(result.stage0.rejected)),
            "review": len(list(result.stage0.review)),
        },
        "elapsed_seconds": elapsed,
        "mean_instance_f1": float(np.mean(values)) if values else None,
        "n_scored": len(values),
        "decision_coverage": len(values) / len(fields) if fields else 0.0,
        "instance_f1": per_field,
        "cp_anywhere_version": result.cp_anywhere_version,
        "peak_memory_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "autosegment.json", payload)
    return payload


def main() -> None:
    """Run the AutoSegment baseline on a staged panel or the pilot fields."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="kind", required=True)
    panel = sub.add_parser("panel")
    panel.add_argument("module", choices=PANEL_MODULES)
    panel.add_argument("archive", type=Path)
    panel.add_argument("expected")
    panel.add_argument("out", type=Path)
    panel.add_argument("--channel")
    pilot = sub.add_parser("pilot")
    pilot.add_argument("benchmark", type=Path)
    pilot.add_argument("data", type=Path)
    pilot.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.kind == "panel":
        _run_panel(
            args.module,
            args.archive,
            args.expected,
            args.out,
            with_channel=args.channel,
        )
    else:
        _run_pilot(args.benchmark, args.data, args.out)


if __name__ == "__main__":
    main()
