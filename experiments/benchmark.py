"""Fit on development partitions or evaluate frozen artifacts on test records."""

import argparse
import csv
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import numpy as np

from morphcerna.evaluation import grouped_interval, qc_metrics, segmentation_metrics
from morphcerna.experiment import Record, read_records, training_arrays
from morphcerna.models import load_model, train_models
from morphcerna.schemas import TASKS

FAMILIES = ("fixed", "lightgbm", "catboost", "tabpfn")


def _paths(run: Path, partition: str) -> list[Record]:
    records = read_records(run / f"{partition}.jsonl")
    if not records or {r["split"] for r in records} != {partition}:
        raise ValueError(f"invalid {partition} records")
    return records


def _validate_groups(*partitions: list[Record]) -> None:
    assignment: dict[tuple[str, str], str] = {}
    for records in partitions:
        for row in records:
            group = (row["dataset"], row["group"])
            if assignment.setdefault(group, row["split"]) != row["split"]:
                raise ValueError(f"acquisition group overlaps partitions: {group}")


def _matrices(records: list[Record]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return {task: training_arrays(records, task, records[0]["split"]) for task in TASKS}


def _metrics(records: list[Record], outputs: dict[str, np.ndarray]) -> dict[str, Any]:
    qc = [row for row in records if row["qc_label"] is not None]
    seg = [row for row in records if row["utilities"]]
    _, y = training_arrays(qc, "image_qc", records[0]["split"])
    p = outputs["image_qc"]
    qc_by_condition = {}
    for condition in sorted({r["condition"] for r in qc}):
        keep = np.asarray([r["condition"] == condition for r in qc])
        values = qc_metrics(y[keep], p[keep])
        values["n"] = int(keep.sum())
        values["accuracy_ci95_grouped"] = grouped_interval(
            (p.argmax(axis=1) == y)[keep],
            [r["group"] for r in qc if r["condition"] == condition],
        )
        qc_by_condition[condition] = values
    return {
        "BBBC006v1": {
            "n": len(qc),
            "overall": qc_metrics(y, p),
            "by_condition": qc_by_condition,
        },
        "BBBC039v1": segmentation_metrics(
            seg, outputs["algorithm_selection"], outputs["parameter_configuration"]
        ),
    }


def _worker(stage: str, run: Path, family: str, *args: str) -> None:
    # Native OpenMP libraries from different model families can deadlock when
    # loaded together in one process, even with single-worker preprocessing.
    subprocess.run(
        [sys.executable, __file__, stage, str(run), "--families", family, *args],
        check=True,
        timeout=100,
    )


def _score_family(
    run: Path, family: str, split: str, checkpoint: Path, out: Path
) -> None:
    x = {task: pair[0] for task, pair in _matrices(_paths(run, split)).items()}
    start = perf_counter()
    models = {
        task: load_model(run / "models" / family / task, checkpoint=checkpoint)
        for task in TASKS
    }
    initialize = perf_counter() - start
    start = perf_counter()
    predictions = {task: model.predict_proba(x[task]) for task, model in models.items()}
    batch_seconds = perf_counter() - start
    samples = {}
    for task, model in models.items():
        model.predict_proba(x[task][0:1])
        timings = []
        for pos in range(min(7, len(x[task]))):
            start = perf_counter()
            model.predict_proba(x[task][pos : pos + 1])
            timings.append(perf_counter() - start)
        samples[task] = timings
    timing = {
        "load_seconds": initialize,
        "batch_seconds": batch_seconds,
        "batch_rows": {k: len(v) for k, v in x.items()},
        "warm_samples_seconds": samples,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if platform.system() == "Darwin" else 1024),
    }
    np.savez_compressed(out, allow_pickle=False, **predictions)
    out.with_suffix(".json").write_text(json.dumps(timing))


def _score(
    run: Path,
    records: list[Record],
    families: tuple[str, ...],
    kev_output: Path | None = None,
) -> tuple[dict, dict, dict]:
    inputs = _matrices(records)
    timing, predictions = {}, {}
    with TemporaryDirectory(dir=run) as temporary:
        for family in families:
            output = Path(temporary) / f"{family}.npz"
            split = records[0]["split"]
            _worker(
                "score-family", run, family, "--partition", split, "--out", str(output)
            )
            with np.load(output, allow_pickle=False) as data:
                predictions[family] = {task: data[task] for task in TASKS}
            timing[family] = json.loads(output.with_suffix(".json").read_text())
            print(f"Scored {family} on {split}", flush=True)
    if kev_output is not None:
        with np.load(kev_output, allow_pickle=False) as artifact:
            predictions["kev3"] = {task: artifact[task] for task in TASKS}
        for task in TASKS:
            p = predictions["kev3"][task]
            if len(p) != len(inputs[task][0]) or not np.allclose(p.sum(axis=1), 1):
                raise ValueError(
                    f"Kev prediction shape/probability mismatch for {task}"
                )
    report = {
        family: _metrics(records, output) for family, output in predictions.items()
    }
    return report, timing, predictions


def _chosen(validation: dict) -> dict[str, str]:
    return {
        "image_qc": max(
            validation, key=lambda k: validation[k]["BBBC006v1"]["overall"]["macro_f1"]
        ),
        "algorithm_selection": min(
            validation, key=lambda k: validation[k]["BBBC039v1"]["algorithm_regret"]
        ),
        "parameter_configuration": min(
            validation, key=lambda k: validation[k]["BBBC039v1"]["parameter_regret"]
        ),
    }


def _write_failures(run: Path, score: dict) -> None:
    rows = sorted(score["per_field"], key=lambda r: (-r["regret"], r["image_id"]))
    with (run / "failure-cases.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows[:12])


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _audit(run: Path, names: tuple[str, ...]) -> dict:
    base = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    sources = sorted(Path("src/morphcerna").rglob("*.py")) + sorted(
        Path("experiments").glob("*.py")
    )
    return {
        "base_commit": base,
        "worktree_snapshot": {
            str(p): _digest(p) for p in sources if p.name != "_version.py"
        },
        "locked_dependencies_sha256": _digest(Path("uv.lock")),
        "seed": 237,
        "machine": platform.platform(),
        "processor": platform.machine(),
        "model_threads_env": {
            k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        },
        "dependencies": {
            k: version(k)
            for k in ("cp-anywhere", "lightgbm", "catboost", "tabpfn", "torch")
        },
        "tables": {
            s: {
                "sha256": _digest(run / f"{s}.jsonl"),
                "rows": dict(Counter(r["dataset"] for r in _paths(run, s))),
            }
            for s in names
        },
    }


def _save_predictions(path: Path, outputs: dict[str, np.ndarray]) -> None:
    with path.open("xb") as stream:
        np.savez_compressed(stream, allow_pickle=False, **outputs)


def _evaluate(
    run: Path,
    families: tuple[str, ...],
    with_kev: bool,
    *,
    save_predictions: bool = False,
) -> None:
    metrics_path = run / "metrics.json"
    if metrics_path.exists():
        raise FileExistsError(metrics_path)
    train, validation = (_paths(run, s) for s in ("train", "validation"))
    _validate_groups(train, validation)
    val, _, val_outputs = _score(
        run,
        validation,
        families,
        run / "kev-validation.npz" if with_kev else None,
    )
    selected = _chosen(val)
    (run / "selection.json").write_text(json.dumps(selected, indent=2) + "\n")
    test = _paths(run, "test")
    _validate_groups(train, validation, test)
    report, timing, outputs = _score(
        run, test, families, run / "kev-test.npz" if with_kev else None
    )
    if save_predictions:
        path = run / "predictions"
        path.mkdir()
        for split, predictions in (("validation", val_outputs), ("test", outputs)):
            for family, output in predictions.items():
                _save_predictions(path / f"{family}-{split}.npz", output)
    combination = _metrics(test, {t: outputs[selected[t]][t] for t in TASKS})
    fixed = report["fixed"]["BBBC039v1"]["per_field"]
    for candidate in [*report.values(), combination]:
        seg = candidate["BBBC039v1"]
        rows = seg["per_field"]
        assert [r["image_id"] for r in rows] == [r["image_id"] for r in fixed]
        diffs = np.asarray(
            [
                a["instance_f1"] - b["instance_f1"]
                for a, b in zip(rows, fixed, strict=True)
            ]
        )
        seg["paired_delta_vs_fixed"] = float(diffs.mean())
        seg["paired_delta_ci95_grouped"] = grouped_interval(
            diffs, [r["group"] for r in rows]
        )
    _write_failures(run, combination["BBBC039v1"])
    scales = 1 if platform.system() == "Darwin" else 1024
    receipt = {
        "split_audit": _audit(run, ("train", "validation", "test")),
        "selected_on_validation": selected,
        "validation": val,
        "test": report,
        "composed_test": combination,
        "timings": timing,
        "peak_rss_bytes_coordinator_only": resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss
        * scales,
        "feature_extraction_seconds": {
            dataset: [r["feature_seconds"] for r in test if r["dataset"] == dataset]
            for dataset in {r["dataset"] for r in test}
        },
    }
    with metrics_path.open("x") as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)


def main() -> None:
    """Fit local models, or evaluate the frozen models after test preparation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("fit", "fit-family", "score-family", "evaluate", "kev-input")
    )
    parser.add_argument("run", type=Path)
    parser.add_argument("--partition", choices=("train", "validation", "test"))
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
    parser.add_argument("--with-kev", action="store_true")
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    run = args.run
    checkpoint = run / "tabpfn-v2-classifier-v2_default.ckpt"
    if args.stage == "fit":
        for family in args.families:
            _worker("fit-family", run, family)
    elif args.stage == "score-family":
        _score_family(run, args.families[0], args.partition, checkpoint, args.out)
    elif args.stage == "fit-family":
        train_models(
            _paths(run, "train"),
            _paths(run, "validation"),
            run / "models",
            tuple(args.families),
            checkpoint=checkpoint,
        )
    elif args.stage == "kev-input":
        matrices = _matrices(_paths(run, args.partition))
        with (run / f"kev-input-{args.partition}.npz").open("xb") as stream:
            np.savez_compressed(
                stream,
                allow_pickle=False,
                **{task: data[0] for task, data in matrices.items()},
                **{
                    f"{task}_y": data[1]
                    for task, data in matrices.items()
                    if args.partition != "test"
                },
            )
    else:
        _evaluate(
            run,
            tuple(args.families),
            args.with_kev,
            save_predictions=args.save_predictions,
        )


if __name__ == "__main__":
    main()
