"""Create a local report and review-only model card staging areas."""

# Markdown tables, prose, and source URLs are kept intact in the templates.
# ruff: noqa: E501

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from statistics import median

FILE_ROOT = Path(__file__).resolve().parents[1]
MODEL_LICENSE = {
    "lightgbm": "bsd-3-clause",
    "catboost": "bsd-3-clause",
    "tabpfn": "other",
    "kev3": "apache-2.0",
}
DISPLAY = {
    "fixed": "Fixed recipe",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
    "tabpfn": "TabPFN v2",
    "kev3": "Kev-derived",
    "composed": "Validation-selected mix",
}


def _metric_row(family: str, scores: dict) -> str:
    focus = scores["BBBC006v1"]
    unseen = focus["by_condition"]["held_out_z"]["per_class"]["out_of_focus"]
    seg = scores["BBBC039v1"]
    return (
        f"| {DISPLAY[family]} | {focus['overall']['macro_f1']:.3f} | "
        f"{unseen['recall']:.3f} | "
        f"{seg['algorithm_top1']:.3f} | {seg['algorithm_regret']:.3f} | "
        f"{seg['parameter_regret']:.3f} | {seg['chain_mean_f1']:.3f} |"
    )


def _paired_summary(combined: dict) -> str:
    delta = f"The paired difference from the fixed recipe was {combined['paired_delta_vs_fixed']:+.3f}"
    interval = combined["paired_delta_ci95_grouped"]
    if interval is None:
        return (
            f"{delta}. The grouped interval is unavailable with fewer than two plates."
        )
    low, high = interval
    verdict = "The interval includes zero. The run does not establish an improvement over the fixed recipe."
    if low > 0:
        verdict = "The interval favors the validation-selected mix in this benchmark."
    elif high < 0:
        verdict = "The interval favors the fixed recipe in this benchmark."
    return f"{delta} (grouped 95% interval {low:+.3f} to {high:+.3f}). {verdict}"


def _chain_coverage(rows: list[dict]) -> list[str]:
    lines = [
        "## Segmentation recommendations after abstention",
        "",
        "The paired scores use forced choices. This table applies one confidence threshold to both segmentation decisions in the validation-selected mix.",
        "It excludes focus because the segmentation dataset has no independent focus labels.",
        "",
        "| Minimum confidence | Fields with both decisions | Mean instance F1 among those fields |",
        "| ---: | ---: | ---: |",
    ]
    for threshold in (0.5, 0.7, 0.9):
        kept = [
            row["instance_f1"]
            for row in rows
            if min(row["algorithm_confidence"], row["parameter_confidence"])
            >= threshold
        ]
        score = f"{sum(kept) / len(kept):.3f}" if kept else "—"
        lines.append(f"| {threshold:.2f} | {len(kept)} / {len(rows)} | {score} |")
    return [*lines, ""]


def _report(run: Path, root: Path, metrics: dict) -> None:
    combined = metrics["composed_test"]["BBBC039v1"]
    focus = metrics["composed_test"]["BBBC006v1"]
    selected = metrics["selected_on_validation"]
    n_plates = combined["n_groups"]
    plates = "plate" if n_plates == 1 else "plates"
    report = [
        "# Held-out benchmark",
        "",
        f"The validation-selected mix scored {combined['chain_mean_f1']:.3f} instance F1 "
        f"on {combined['n']} fields from {n_plates} held-out {plates}. {_paired_summary(combined)}",
        "",
        "## Paired scores",
        "",
        "| Candidate | Focus macro F1 | Out-of-focus recall at unseen offsets | Algorithm top-1 | Algorithm regret | Parameter regret | Chained instance F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        *[_metric_row(key, data) for key, data in metrics["test"].items()],
        _metric_row("composed", metrics["composed_test"]),
        "",
        "Chosen on validation: "
        + ", ".join(
            f"{key.replace('_', ' ')}: {DISPLAY[family]}"
            for key, family in selected.items()
        )
        + ".",
        "",
        f"Focus was scored on {focus['n']} fields, including "
        f"{focus['by_condition']['held_out_z']['n']} from focal offsets omitted during development.",
        "The segmentation data lacks independent focus labels. The scored chain combines algorithm selection and configuration, not QC filtering.",
        "This pilot does not establish transfer to another microscope or assay.",
        "",
        *_chain_coverage(combined["per_field"]),
        "## CPU cost",
        "",
        "| Candidate | Focus median warm ms | Algorithm median warm ms | Configuration median warm ms |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key, data in metrics["timings"].items():
        values = [
            median(times) * 1000 for times in data["warm_samples_seconds"].values()
        ]
        report.append(
            f"| {DISPLAY[key]} | " + " | ".join(f"{v:.3f}" for v in values) + " |"
        )
    kev_times = run / "kev-test.timing.json"
    kev = json.loads(kev_times.read_text()) if kev_times.exists() else None
    if kev is not None:
        values = [
            median(entry["warm_samples_seconds"]) * 1000
            for entry in kev["tasks"].values()
        ]
        report.append(
            "| Kev-derived | " + " | ".join(f"{v:.3f}" for v in values) + " |"
        )
    report += [
        "",
        "Timings are CPU wall-clock samples on the machine identified by the run receipt. They exclude feature extraction and model load.",
        "",
    ]
    for key, samples in sorted(metrics["feature_extraction_seconds"].items()):
        report.append(
            f"- {key} feature extraction: {median(samples) * 1000:.2f} ms median per field over {len(samples)} fields (parallel preparation; not a serial runtime benchmark)."
        )
    for key, timing in metrics["timings"].items():
        rss = timing["peak_rss_bytes"] / (1024 * 1024)
        report.append(
            f"- {DISPLAY[key]}: {rss:.1f} MiB peak RSS in its own CPU process."
        )
    if kev is not None:
        report.append(
            f"- Kev CPU test prediction: {kev['peak_rss_bytes'] / (1024 * 1024):.1f} MiB peak process RSS."
        )
    report += [
        "",
        "`metrics.json` preserves raw timings, calibration, the coverage sweep and per-field decisions. `failure-cases.csv` lists the largest segmentation regret cases. Scores are recommendations, not automatic actions.",
        "",
    ]
    (root / "results.md").write_text("\n".join(report))


def _card(path: Path, family: str, metrics: dict) -> None:
    seg = metrics[family]["BBBC039v1"]
    focus = metrics[family]["BBBC006v1"]["overall"]
    title = (
        "TabPFN for morphcerna"
        if family == "tabpfn"
        else f"morphcerna: {DISPLAY[family]}"
    )
    lines = [
        "---",
        f"license: {MODEL_LICENSE[family]}",
        "tags:",
        "  - microscopy",
        "  - research",
        "---",
        "",
        f"# {title}",
        "",
        "This is a local research artifact staged for review, not a deployed service.",
        "",
        "## Training and evaluation",
        "",
        "Focus uses expert-defined focal-plane labels from [BBBC006v1](https://bbbc.broadinstitute.org/BBBC006). "
        "Segmentation uses independent nuclei masks from [BBBC039v1](https://bbbc.broadinstitute.org/BBBC039). "
        "Both datasets are CC0. Measure the DNA plane using CP Anywhere 0.0.7 plus the version 0.1 feature schema. "
        "Development partitions are disjoint by well or plate. See the source manifest and benchmark receipt for versions, hashes and seeds.",
        "",
        f"Held-out focus macro F1: {focus['macro_f1']:.3f}. BBBC039 chained instance F1: {seg['chain_mean_f1']:.3f}; "
        f"algorithm regret: {seg['algorithm_regret']:.3f}; configuration regret: {seg['parameter_regret']:.3f}.",
        "",
        "## Intended use and limitations",
        "",
        "For a bounded comparison of research recommendations on comparable single-channel DNA fluorescence images. "
        "Do not automate experimental decisions or assume confidence transfers to new labs, instruments, cell types or assays. "
        "The two datasets do not provide joint QC and segmentation ground truth. The test sets are small.",
        "",
        "## CPU inference",
        "",
    ]
    if family == "tabpfn":
        lines += ["Built with PriorLabs-TabPFN.", ""]
    if family == "kev3":
        lines += [
            "Use the separate pinned Kev environment and the pinned external base/adapter in `sources.json`. The package does not contain upstream weights.",
            "Run `experiments/kev.py predict` with the staged artifact and label-free feature matrices. See the project methodology for commands.",
        ]
    else:
        lines += [
            "Install the project benchmark extra. Use `morphcerna evaluate your-dna-plane.tif --models /path/to/this/artifact`."
        ]
        if family == "tabpfn":
            lines += [
                "Use the pinned external Prior Labs checkpoint with `--checkpoint`; the fitted numeric contexts are not fine-tuned weights. "
                "See the [Prior Labs License](https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/275f19d2add9c2c0de38f9ebaded3856599fa2e7/LICENSE.txt) and review attribution before distribution."
            ]
    lines += [
        "",
        "Implementation and citation: <https://github.com/d33bs/morphcerna>.",
        "",
    ]
    (path / "README.md").write_text("\n".join(lines))


def _stage(run: Path, output: Path, metrics: dict) -> None:
    staged = {}
    for family in sorted(MODEL_LICENSE.keys() & metrics["test"].keys()):
        path = output / family
        source = run / "kev3" if family == "kev3" else run / "models" / family
        shutil.copytree(source, path)
        license_path = run / "licenses" / f"{family}.txt"
        if family in ("tabpfn", "kev3"):
            shutil.copy(license_path, path / "LICENSE")
        else:
            shutil.copy(FILE_ROOT / "LICENSE", path)
        if family == "kev3":
            shutil.copy(run / "licenses" / "kev-adapter.txt", path / "LICENSE-Kev")
            shutil.copy(FILE_ROOT / "experiments" / "kev-requirements.txt", path)
            (path / "NOTICE").write_text(
                "This bundle contains modifications of the Kev 0.8B adapter by Jared Palmer.\n"
                "Its external Qwen3.5-0.8B base is by Alibaba Cloud.\n"
                "morphcerna updates the final-layer LoRA tensors and adds three task heads.\n"
                "The original adapter, base weights and pointer head are not included.\n"
            )
        shutil.copy(FILE_ROOT / "CITATION.cff", path)
        shutil.copy(FILE_ROOT / "experiments" / "manifests" / "sources.json", path)
        shutil.copytree(FILE_ROOT / "src" / "morphcerna" / "specs", path / "specs")
        (path / "benchmark-receipt.json").write_text(
            json.dumps(metrics["split_audit"], indent=2) + "\n"
        )
        _card(path, family, metrics["test"])
        files = sorted(item for item in path.rglob("*") if item.is_file())

        def digest(p: Path) -> str:
            with p.open("rb") as stream:
                return hashlib.file_digest(stream, "sha256").hexdigest()

        hashes = {str(item.relative_to(path)): digest(item) for item in files}
        (path / "SHA256SUMS").write_text(
            "".join(f"{checksum}  {file}\n" for file, checksum in hashes.items())
        )
        staged[family] = {
            "directory": family,
            "license": MODEL_LICENSE[family],
            "hugging_face": None,
            "files": hashes,
        }
    (output / "models.json").write_text(
        json.dumps({"schema_version": "0.1", "models": staged}, indent=2) + "\n"
    )


def _plot(run: Path, metrics: dict) -> None:
    """Write a simple, zero-based comparison plot rather than rescaling differences."""
    rows = [*metrics["test"].items(), ("composed", metrics["composed_test"])]
    height = 46 + 31 * len(rows)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="660" height="{height}" role="img">',
        "<title>Mean chained instance F1 on held-out BBBC039 fields</title>",
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="12" y="20" font-family="sans-serif" font-size="15">Held-out chain F1 (0-1)</text>',
    ]
    for i, (key, row) in enumerate(rows):
        f1 = row["BBBC039v1"]["chain_mean_f1"]
        y = 35 + 31 * i
        parts += [
            f'<text x="12" y="{y + 15}" font-family="sans-serif" font-size="13">{DISPLAY[key]}</text>',
            f'<rect x="178" y="{y}" width="420" height="20" fill="#e5ecee"/>',
            f'<rect x="178" y="{y}" width="{420 * f1:.2f}" height="20" fill="#29686b"/>',
            f'<text x="606" y="{y + 15}" font-family="sans-serif" font-size="13">{f1:.3f}</text>',
        ]
    (run / "chain-f1.svg").write_text("\n".join([*parts, "</svg>", ""]))


def main() -> None:
    """Generate local artifacts only; this command does not authenticate or upload."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--output", type=Path, help="new report directory (default: run)"
    )
    args = parser.parse_args()
    metrics = json.loads((args.run / "metrics.json").read_text())
    output = args.output if args.output is not None else args.run
    if args.output is not None:
        output.mkdir(parents=True)
    staged = output / "release-review"
    staged.mkdir()
    _report(args.run, output, metrics)
    _plot(output, metrics)
    _stage(args.run, staged, metrics)


if __name__ == "__main__":
    main()
