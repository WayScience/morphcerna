"""Build one offline report from the saved pilot, controls, and transfer run."""

import argparse
import gzip
import json
from base64 import b64encode
from collections.abc import Iterable
from html import escape
from io import BytesIO
from pathlib import Path
from statistics import mean, median
from string import Template

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from skimage.segmentation import find_boundaries

from experiments.build_site import TEMPLATE
from experiments.transfer import aits_fields
from experiments.verify_comparison import _paired, _probabilities, _require_match
from experiments.visual_evidence import _limits, _thumbnail
from morphcerna.datasets import BBBC039_SHA256, Field, bbbc006, bbbc039, sha256
from morphcerna.evaluation import qc_metrics
from morphcerna.experiment import QC_CLASSES, read_records
from morphcerna.segmentation import GRID, instance_f1, segment

MODELS = {
    "fixed": ("Fixed recipe", "#ffd166"),
    "kev3": ("Kev fine-tuned", "#f98ed4"),
    "heads-only": ("Kev frozen backbone", "#b9f571"),
    "kev-pointer": ("Kev original pointer", "#ffad5b"),
    "lightgbm": ("LightGBM", "#55deff"),
    "catboost": ("CatBoost", "#ff8175"),
    "tabpfn": ("TabPFN v2", "#a4b2ff"),
    "tabicl-pretrained": ("TabICLv2 pretrained", "#4ce8ad"),
    "tabicl-validation-selected": ("TabICLv2 selected", "#d197ff"),
    "composed": ("Validation-selected mix", "#e8ecf6"),
}
MODEL_DESCRIPTIONS = {
    "fixed": "Uses a focus threshold learned on training images. Uses the same "
    "segmentation recipe for every image.",
    "kev3": "Starts from pretrained Kev, which uses a Qwen language model. "
    "It updates part of the shared model and fits a separate predictor for each task.",
    "heads-only": "Fits the same three task predictors as fine-tuned Kev, "
    "but leaves the shared model unchanged.",
    "kev-pointer": "Uses the original Kev model to pick from the allowed choices. "
    "It receives no extra training on microscopy data.",
    "lightgbm": "Fits a separate set of decision trees for each task. Each tree "
    "builds on the predictions of the earlier trees.",
    "catboost": "Also fits a separate set of decision trees for each task. "
    "It builds and combines the trees differently from LightGBM.",
    "tabpfn": "Uses a pretrained model for tables. It predicts from labeled "
    "training rows without changing the model weights.",
    "tabicl-pretrained": "Uses a different pretrained model for tables. Like "
    "TabPFN, it uses labeled training rows without changing the model weights.",
    "tabicl-validation-selected": "Starts from pretrained TabICLv2. Validation "
    "selected updated weights for focus and algorithm, but kept the original "
    "weights for configuration.",
    "composed": "Uses one method per task, based on validation scores: LightGBM "
    "for focus, the fixed rule for algorithm, and CatBoost for configuration.",
}
TASKS: tuple[str, ...] = ("image_qc", "algorithm_selection", "parameter_configuration")
QC, SEG = "BBBC006v1", "BBBC039v1"
REFERENCE = "#6ba2ff"
ALGORITHMS = {"otsu_components": "Connected components", "otsu_watershed": "Watershed"}
PREVIEW_EDGE = 480


def _json(path: Path) -> dict:
    return json.loads(path.read_text())


def _number(value: float) -> str:
    return f"{value:.3f}"


def _interval(values: list[float] | None) -> str:
    return " to ".join(f"{value:+.3f}" for value in values) if values else "—"


def _score_cell(value: str | float) -> str:
    if isinstance(value, float):
        return f'<td data-value="{value!r}">{value:.5f}</td>'
    return f"<td>{escape(str(value))}</td>"


def _table(
    title: str,
    headings: tuple[str, ...],
    rows: Iterable[Iterable[str | float]],
    *,
    sort_column: int | None = None,
) -> str:
    head = "".join(
        f'<th scope="col"{sort}>{escape(label)}</th>'
        for i, label in enumerate(headings)
        for sort in [' aria-sort="descending"' if i == sort_column else ""]
    )
    body = "".join(
        f'<tr><th scope="row">{escape(str(first))}</th>'
        + "".join(_score_cell(value) for value in rest)
        + "</tr>"
        for first, *rest in rows
    )
    return (
        '<div class="table-wrap" tabindex="0"><table>'
        f"<caption>{escape(title)}</caption><thead><tr>{head}</tr></thead>"
        f"<tbody>{body}</tbody></table></div>"
    )


def _png(image: Image.Image) -> str:
    stream = BytesIO()
    image.save(stream, format="PNG", optimize=True)
    return "data:image/png;base64," + b64encode(stream.getvalue()).decode("ascii")


def _outline_image(gray: Image.Image, mask: NDArray, color: str) -> str:
    edge = Image.fromarray(find_boundaries(mask, mode="inner").astype(np.uint8) * 255)
    alpha = edge.resize(gray.size, Image.Resampling.BOX).point(
        [min(255, value * 4) for value in range(256)]
    )
    return _png(
        Image.composite(Image.new("RGB", gray.size, color), gray.convert("RGB"), alpha)
    )


def _rebuild_mask(pixels: NDArray, reference: NDArray, row: dict) -> NDArray:
    algorithm = row["algorithm"]
    mask = segment(pixels, algorithm, GRID[algorithm][row["configuration_index"]])
    if not np.isclose(
        instance_f1(reference, mask), row["instance_f1"], atol=1e-12, rtol=0
    ):
        raise ValueError("reconstructed mask does not match the saved score")
    return mask


def _preview(pixels: NDArray, limits: tuple[float, float]) -> Image.Image:
    height, width = pixels.shape
    scale = min(1, PREVIEW_EDGE / max(height, width))
    return _thumbnail(pixels, (round(width * scale), round(height * scale)), limits)


def _panel(label: str, color: str, image: str, details: str, model: str) -> str:
    chip = (
        f'<span class="color" style="--outline:{color}" aria-hidden="true"></span>'
        if color
        else ""
    )
    return (
        f'<figure data-model="{model}"><figcaption>{chip}{escape(label)}</figcaption>'
        f'<img src="{image}" alt="{escape(label)}">'
        f"<p>{escape(details)}</p></figure>"
    )


def _example(field: Field, choices: dict, label: str) -> str:
    if field.mask is None:
        raise ValueError("example has no reference annotation")
    masks = {}
    for row in choices.values():
        if (row["image_id"], row["group"]) != (field.image_id, field.group):
            raise ValueError("example does not match the saved field and plate")
        key = (row["algorithm"], row["configuration_index"])
        if key not in masks:
            masks[key] = _rebuild_mask(field.pixels, field.mask, row)
        elif not np.isclose(
            instance_f1(field.mask, masks[key]), row["instance_f1"], atol=1e-12, rtol=0
        ):
            raise ValueError("models with the same mask disagree on the saved score")
    height, width = field.pixels.shape
    edge = min(288, height, width)
    y, x = (height - edge) // 2, (width - edge) // 2
    center = (slice(y, y + edge), slice(x, x + edge))
    limits = _limits(field.pixels)

    def panels(region: tuple[slice, slice]) -> str:
        gray = _preview(field.pixels[region], limits)
        reference = field.mask
        assert reference is not None
        views = [
            _panel("Input image", "", _png(gray), "No outlines", "input"),
            _panel(
                "Manual outlines",
                REFERENCE,
                _outline_image(gray, reference[region], REFERENCE),
                "Reference annotation",
                "reference",
            ),
        ]
        for model, row in choices.items():
            algorithm, index = row["algorithm"], row["configuration_index"]
            configuration = GRID[algorithm][index]
            score = _number(row["instance_f1"])
            caption = (
                f"F1 {score} · {ALGORITHMS[algorithm]} · "
                f"scale {configuration['threshold_scale']} · "
                f"min {configuration['min_area']} px²"
            )
            name, color = MODELS[model]
            image = _outline_image(gray, masks[algorithm, index][region], color)
            views.append(_panel(name, color, image, caption, model))
        return '<div class="image-grid">' + "".join(views) + "</div>"

    return (
        '<article class="example">'
        f'<h3>{escape(label)}</h3><p class="sample">{escape(field.image_id)}'
        f" · Plate {escape(field.group)}</p>"
        f"<p>Matched center crop ({edge} &times; {edge} pixels). "
        "Captions report full-field F1.</p>"
        f"{panels(center)}<details open><summary>"
        f"Whole field ({width} &times; {height} pixels)</summary>"
        f"{panels((slice(None), slice(None)))}</details></article>"
    )


def _examples(fields: Iterable[Field], models: dict, cohort: str) -> str:
    by_model = {
        model: {row["image_id"]: row for row in score["per_field"]}
        for model, score in models.items()
    }
    ranked = sorted(
        by_model["fixed"],
        key=lambda key: (
            by_model["kev3"][key]["instance_f1"]
            - by_model["fixed"][key]["instance_f1"],
            key,
        ),
    )
    if any(
        len(rows) != len(scores["per_field"]) or rows.keys() != by_model["fixed"].keys()
        for rows, scores in zip(by_model.values(), models.values(), strict=True)
    ):
        raise ValueError("model fields do not match the fixed recipe")
    selected = {
        ranked[0]: "Largest Kev fine-tuned drop vs. fixed",
        ranked[(len(ranked) - 1) // 2]: "Middle Kev fine-tuned difference vs. fixed",
    }
    crops = {
        field.image_id: _example(
            field,
            {model: rows[field.image_id] for model, rows in by_model.items()},
            f"{cohort}: {selected[field.image_id]}",
        )
        for field in fields
        if field.image_id in selected
    }
    if crops.keys() != selected.keys():
        raise ValueError("example fields missing from source archive")
    return "".join(crops[key] for key in selected)


def _focus_examples(data: Path, records: list, predictions: dict) -> str:
    fields = {field.image_id: field for field in bbbc006(data, "test")}
    ids = [row["image_id"] for row in records]
    if set(ids) != fields.keys() or len(set(ids)) != len(ids):
        raise ValueError("focus fields do not match frozen pilot")
    groups = sorted({r["group"] for r in records})
    well = groups[0]
    positions = [i for i, r in enumerate(records) if r["group"] == well]
    limits = _limits(np.stack([fields[ids[i]].pixels for i in positions]))
    panels = []
    headings = ["Model"]
    for i in positions:
        field = fields[ids[i]]
        if (field.group, field.qc_label) != (
            records[i]["group"],
            records[i]["qc_label"],
        ):
            raise ValueError("focus label or well differs")
        reference = (field.qc_label or "").replace("_", " ")
        panels.append(
            _panel(
                field.image_id,
                "",
                _png(_preview(field.pixels, limits)),
                f"Reference: {reference}",
                "focus",
            )
        )
        headings.append(field.image_id)
    scores = []
    for model, values in predictions.items():
        row = [MODELS[model][0]]
        for i in positions:
            choice = QC_CLASSES[int(values[i].argmax())]
            mark = " · wrong" if choice != records[i]["qc_label"] else ""
            row.append(f"{choice.replace('_', ' ')} ({values[i].max():.0%}){mark}")
        scores.append(row)
    return (
        f"<p>First test well by ID: {escape(well)}. "
        "The planes share one brightness scale. Focus labels describe the image, "
        "not individual nuclei, so there are no outlines.</p>"
        '<div class="image-grid">'
        + "".join(panels)
        + "</div>"
        + _table("Top focus calls and their probabilities", tuple(headings), scores)
    )


def _load_pilot(runs: Path) -> tuple[dict, dict, dict]:
    pilot = runs / "coreweave-263/benchmark"
    metrics = _json(pilot / "metrics.json")
    tag = metrics["split_audit"]["tables"]["test"]["sha256"]
    if sha256(pilot / "test.jsonl") != tag:
        raise ValueError("pilot test table hash differs")
    pointer = runs / "kev-pointer-pilot"
    pointer_scores = _json(pointer / "metrics.json")
    tabicl = runs / "coreweave-275-verified"
    tabicl_scores = _json(tabicl / "comparison.json")
    if pointer_scores["table_sha256"] != tag or tabicl_scores["test_sha256"] != tag:
        raise ValueError("follow-up runs used a different test table")
    if sha256(pointer / "kev-pointer.npz") != pointer_scores["predictions_sha256"]:
        raise ValueError("original pointer prediction hash differs")
    scores = {
        **metrics["test"],
        "heads-only": _json(runs / "coreweave-272/comparison.json")["control"],
        "kev-pointer": pointer_scores["scores"],
        "tabicl-pretrained": tabicl_scores["variants"]["pretrained"]["scores"],
        "tabicl-validation-selected": tabicl_scores["variants"]["finetuned"]["scores"],
        "composed": metrics["composed_test"],
    }
    files = {
        model: pilot / "predictions" / f"{model}-test.npz" for model in metrics["test"]
    }
    files.update(
        {
            "heads-only": runs / "coreweave-272/control.npz",
            "kev-pointer": pointer / "kev-pointer.npz",
            "tabicl-pretrained": tabicl / "test/pretrained.npz",
            "tabicl-validation-selected": tabicl / "test/finetuned.npz",
        }
    )
    return metrics, scores, files


def _model_definitions() -> str:
    items = "".join(
        f"<dt>{escape(label)}</dt><dd>{escape(MODEL_DESCRIPTIONS[model])}</dd>"
        for model, (label, _) in MODELS.items()
    )
    return f"<dl>{items}</dl>"


def _pilot_components(score: dict) -> tuple[float, float, float, float]:
    focus = float(score[QC]["overall"]["macro_f1"])
    seg = score[SEG]
    algorithm = float(seg["mean_oracle_f1"] - seg["algorithm_regret"])
    configuration = float(seg["parameter_mean_f1"])
    return focus, algorithm, configuration, mean((focus, algorithm, configuration))


def _overall_table(scores: dict) -> str:
    rows = [
        (MODELS[key][0], *_pilot_components(score)) for key, score in scores.items()
    ]
    rows.sort(key=lambda row: (-row[-1], row[0]))
    return _table(
        "Pilot: one score across all three tasks",
        (
            "Model",
            "Focus macro F1",
            "Algorithm F1",
            "Configuration F1",
            "Overall score ↑",
        ),
        rows,
        sort_column=4,
    )


def _focus_table(scores: dict) -> str:
    return _table(
        "Pilot: focus quality",
        (
            "Model",
            "Focus macro F1 ↑",
            "Balanced accuracy ↑",
            "In-focus recall ↑",
            "Out-of-focus recall ↑",
            "Out-of-focus recall at unseen offsets ↑",
        ),
        (
            (
                MODELS[model][0],
                _number(score[QC]["overall"]["macro_f1"]),
                _number(score[QC]["overall"]["balanced_accuracy"]),
                *(
                    _number(score[QC]["overall"]["per_class"][label]["recall"])
                    for label in QC_CLASSES
                ),
                _number(
                    score[QC]["by_condition"]["held_out_z"]["per_class"][
                        "out_of_focus"
                    ]["recall"]
                ),
            )
            for model, score in scores.items()
        ),
    )


def _segmentation_tables(pilot: dict, external: dict, task: str) -> str:
    if task == "algorithm_selection":
        headers = ("Top-1 accuracy ↑", "Algorithm regret ↓")
        keys = ("algorithm_top1", "algorithm_regret")
    else:
        headers = (
            "Configuration accuracy ↑",
            "Conditional F1 ↑",
            "Configuration regret ↓",
        )
        keys = ("parameter_accuracy", "parameter_mean_f1", "parameter_regret")
    return "".join(
        _table(
            cohort,
            ("Model", *headers),
            (
                (MODELS[model][0], *(_number(score[key]) for key in keys))
                for model, score in scores.items()
            ),
        )
        for cohort, scores in (
            ("Pilot · BBBC039v1", pilot),
            ("Independent test · Aitslab-bioimaging1", external),
        )
    )


def _chain_table(scores: dict, cohort: str) -> str:
    return _table(
        cohort,
        (
            "Model",
            "Chain F1 ↑",
            "Δ vs. fixed",
            "95% plate interval",
            "Better / same / worse",
        ),
        (
            (
                MODELS[model][0],
                _number(score["chain_mean_f1"]),
                f"{score['paired_delta_vs_fixed']:+.3f}",
                _interval(score["paired_delta_ci95_grouped"]),
                " / ".join(str(pair[key]) for key in ("gain", "tie", "loss")),
            )
            for model, result in scores.items()
            for score in [result.copy()]
            for pair in [_paired(score, scores["fixed"])]
        ),
    )


def _detail_tables(pilot: dict, external: dict, runs: Path, metrics: dict) -> str:
    times = {
        model: timing["warm_samples_seconds"]
        for model, timing in metrics["timings"].items()
    }
    for model, path in (
        ("kev3", "coreweave-263/benchmark/kev-test.timing.json"),
        ("heads-only", "coreweave-272/control.timing.json"),
        ("tabicl-pretrained", "coreweave-275-verified/test/pretrained.json"),
        (
            "tabicl-validation-selected",
            "coreweave-275-verified/test/finetuned.json",
        ),
    ):
        receipt = _json(runs / path)
        times[model] = {
            task: value["warm_samples_seconds"]
            for task, value in receipt.get("tasks", receipt).items()
        }
    runtimes = _table(
        "Warm single-row CPU time (ms, median)",
        ("Model", "Focus", "Algorithm", "Configuration"),
        (
            (
                MODELS[model][0],
                *(f"{1000 * median(times[model][task]):.3f}" for task in TASKS),
            )
            for model in MODELS
            if model in times
        ),
    )
    calibration = _table(
        "Pilot probability error (Brier score, lower is better)",
        ("Model", "Focus", "Algorithm", "Configuration"),
        (
            (
                MODELS[model][0],
                *(
                    _number(section["brier_multiclass"])
                    for section in (
                        score[QC]["overall"],
                        score[SEG]["algorithm_calibration"],
                        score[SEG]["parameter_calibration"],
                    )
                ),
            )
            for model, score in pilot.items()
        ),
    )

    mix = pilot["composed"][SEG]["per_field"]
    coverage = _table(
        "Validation-selected mix: confidence filter on both segmentation decisions",
        ("Minimum probability", "Fields kept", "Mean F1 on fields kept"),
        (
            (
                f"{level:.0%}",
                f"{len(kept)}/{len(mix)}",
                _number(float(np.mean(kept))) if kept else "—",
            )
            for level in (0.50, 0.70, 0.90)
            for kept in [
                [
                    r["instance_f1"]
                    for r in mix
                    if min(r["algorithm_confidence"], r["parameter_confidence"])
                    >= level
                ]
            ]
        ),
    )
    return (
        "<details><summary>Pilot confidence filter</summary>"
        + coverage
        + "</details>"
        + "<details><summary>Calibration and CPU time</summary>"
        + calibration
        + runtimes
        + "<p>Timings exclude feature extraction and model load. "
        "Thread counts differ by run. The pointer used batch timing only, "
        "so it is not in this single-row table.</p></details>"
        + _field_table(
            {model: score[SEG] for model, score in pilot.items()}, "BBBC039v1"
        )
        + _field_table(external, "Aitslab-bioimaging1")
    )


def _field_table(scores: dict, name: str) -> str:
    ids = [row["image_id"] for row in scores["fixed"]["per_field"]]
    by_arm = {
        model: {row["image_id"]: row for row in score["per_field"]}
        for model, score in scores.items()
    }
    table = _table(
        f"{name}: instance F1 by field",
        ("Image ID", *(MODELS[m][0] for m in scores)),
        (
            (
                image_id,
                *(_number(rows[image_id]["instance_f1"]) for rows in by_arm.values()),
            )
            for image_id in ids
        ),
    )
    return f"<details><summary>{name}: all field scores</summary>{table}</details>"


def _snapshot(runs: Path, data: Path, archive: Path) -> dict:
    """Validate the saved evidence and collect public tables and image previews."""
    metrics, pilot_scores, files = _load_pilot(runs)
    pilot = {model: pilot_scores[model] for model in MODELS}
    external = _json(runs / "aits-transfer-verified/metrics.json")["results"]
    if external.keys() != MODELS.keys() - {"composed"}:
        raise ValueError("external model set differs from the report")
    external = {model: external[model] for model in MODELS if model in external}
    for name, digest in BBBC039_SHA256.items():
        if sha256(data / "bbbc039" / name) != digest:
            raise ValueError(f"pilot archive hash differs: {name}")
    records = read_records(runs / "coreweave-263/benchmark/test.jsonl")
    focus = [r for r in records if r["qc_label"] is not None]
    segmentation = [r for r in records if r["utilities"]]
    counts = dict(
        zip(TASKS, (len(focus), len(segmentation), 2 * len(segmentation)), strict=True)
    )
    probabilities = {
        model: _probabilities(file, counts)["image_qc"] for model, file in files.items()
    }
    probabilities["composed"] = probabilities[
        metrics["selected_on_validation"]["image_qc"]
    ]
    labels = np.array([QC_CLASSES.index(row["qc_label"] or "") for row in focus])
    for model, values in probabilities.items():
        _require_match(qc_metrics(labels, values), pilot[model][QC]["overall"], model)
    audit = _json(runs / "coreweave-272/audit.json")
    changed = sum(row["changed_elements"] > 0 for row in audit["adapter"].values())
    pilot_seg = {model: score[SEG] for model, score in pilot.items()}
    return {
        "model_definitions": _model_definitions(),
        "overall_table": _overall_table(pilot),
        "focus_table": _focus_table(pilot),
        "algorithm_tables": _segmentation_tables(
            pilot_seg, external, "algorithm_selection"
        ),
        "configuration_tables": _segmentation_tables(
            pilot_seg, external, "parameter_configuration"
        ),
        "pilot_chain": _chain_table(pilot_seg, "Pilot · BBBC039v1"),
        "external_chain": _chain_table(
            external, "Independent test · Aitslab-bioimaging1"
        ),
        "focus_examples": _focus_examples(
            data / "bbbc006", focus, {m: probabilities[m] for m in MODELS}
        ),
        "pilot_examples": _examples(
            bbbc039(data / "bbbc039", "test"),
            {m: s[SEG] for m, s in pilot.items()},
            "Pilot",
        ),
        "external_examples": _examples(
            aits_fields(archive, with_masks=True), external, "Independent test"
        ),
        "detail_tables": _detail_tables(pilot, external, runs, metrics),
        "focus_fields": len(focus),
        "focus_wells": len({r["group"] for r in focus}),
        "pilot_fields": len(segmentation),
        "pilot_plates": len({r["group"] for r in segmentation}),
        "external_fields": external["fixed"]["n"],
        "external_plates": external["fixed"]["n_groups"],
        "external_fixed": _number(external["fixed"]["chain_mean_f1"]),
        "external_kev": _number(external["kev3"]["chain_mean_f1"]),
        "external_pointer": _number(external["kev-pointer"]["chain_mean_f1"]),
        "adapter_tensors": changed,
    }


def build(runs: Path, data: Path, archive: Path, output: Path) -> None:
    """Write a standalone report, or freeze the input for the Pages build."""
    snapshot = _snapshot(runs, data, archive)
    if output.suffixes[-2:] == [".json", ".gz"]:
        contents = json.dumps(snapshot, ensure_ascii=False, allow_nan=False).encode()
        with output.open("xb") as stream:
            stream.write(gzip.compress(contents, mtime=0))
        return
    html = Template(TEMPLATE.read_text(encoding="utf-8")).substitute(snapshot)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(html)


def main() -> None:
    """Read the archive and run paths from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("runs", "data", "archive", "output"):
        parser.add_argument(path, type=Path)
    args = parser.parse_args()
    build(args.runs, args.data, args.archive, args.output)


if __name__ == "__main__":
    main()
