"""The report must describe the measured cohort, not one hard-coded run."""

import json
import subprocess
import sys
from pathlib import Path

from experiments.report import _report


def _pilot_metrics() -> dict:
    focus = {
        "n": 6,
        "overall": {"macro_f1": 0.5},
        "by_condition": {
            "held_out_z": {
                "macro_f1": 0.25,
                "n": 2,
                "per_class": {"out_of_focus": {"recall": 0.5}},
            }
        },
    }
    segmentation = {
        "n": 3,
        "n_groups": 1,
        "algorithm_top1": 0.5,
        "algorithm_regret": 0.1,
        "parameter_regret": 0.1,
        "chain_mean_f1": 0.8,
        "paired_delta_vs_fixed": 0.0,
        "paired_delta_ci95_grouped": None,
        "per_field": [
            {
                "algorithm_confidence": 0.9,
                "parameter_confidence": 0.6,
                "instance_f1": 0.8,
            },
            {
                "algorithm_confidence": 0.4,
                "parameter_confidence": 0.9,
                "instance_f1": 0.7,
            },
            {
                "algorithm_confidence": 0.8,
                "parameter_confidence": 0.4,
                "instance_f1": 0.3,
            },
        ],
    }
    scores = {"BBBC006v1": focus, "BBBC039v1": segmentation}
    return {
        "composed_test": scores,
        "test": {"fixed": scores},
        "selected_on_validation": {"image_qc": "fixed"},
        "timings": {},
        "feature_extraction_seconds": {},
    }


def test_report_uses_recorded_sample_sizes_and_handles_no_interval(
    tmp_path: Path,
) -> None:
    _report(tmp_path, tmp_path, _pilot_metrics())

    report = (tmp_path / "results.md").read_text()
    assert "3 fields from 1 held-out plate" in report
    assert "Focus was scored on 6 fields, including 2" in report
    assert "interval is unavailable with fewer than two plates" in report
    assert "48 fields" not in report
    assert "Out-of-focus recall at unseen offsets" in report
    assert "| Fixed recipe | 0.500 | 0.500 |" in report


def test_report_counts_chains_only_when_both_heads_pass(tmp_path: Path) -> None:
    _report(tmp_path, tmp_path, _pilot_metrics())

    report = (tmp_path / "results.md").read_text()
    assert "| 0.50 | 1 / 3 | 0.800 |" in report
    assert "| 0.70 | 0 / 3 | — |" in report


def test_report_can_stage_into_a_fresh_directory(tmp_path: Path) -> None:
    run = tmp_path / "frozen run"
    run.mkdir()
    (run / "metrics.json").write_text(json.dumps(_pilot_metrics()))
    output = tmp_path / "release review"
    command = [
        sys.executable,
        "-m",
        "experiments.report",
        str(run),
        "--output",
        str(output),
    ]

    subprocess.run(command, check=True, capture_output=True, timeout=20)
    assert sorted(p.name for p in run.iterdir()) == ["metrics.json"]
    assert (output / "chain-f1.svg").is_file()
    assert (output / "release-review" / "models.json").is_file()
    report = output / "results.md"
    report.write_text("do not overwrite\n")
    failed = subprocess.run(command, check=False, capture_output=True, timeout=20)
    assert failed.returncode != 0
    assert report.read_text() == "do not overwrite\n"
