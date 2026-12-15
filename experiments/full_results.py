"""Build one offline report from the saved pilot, controls, and transfer run."""

import argparse
import gzip
import json
import math
from base64 import b64encode
from collections import Counter
from collections.abc import Iterable
from html import escape
from io import BytesIO
from pathlib import Path
from statistics import mean, median
from string import Template
from typing import NamedTuple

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
    "fixed": "Uses a focus threshold that it learned from training images. "
    "Uses the same segmentation recipe for every image.",
    "kev3": "Starts from the pretrained Kev model, which uses a Qwen language "
    "model. We update part of the shared model. We also fit a separate "
    "predictor for each task.",
    "heads-only": "Fits the same three task predictors as fine-tuned Kev. "
    "It leaves the shared model unchanged.",
    "kev-pointer": "Uses the original Kev model to pick from the allowed "
    "choices. It gets no extra training on microscope images.",
    "lightgbm": "Fits a separate set of decision trees for each task. Each tree "
    "builds on the trees before it.",
    "catboost": "Also fits a separate set of decision trees for each task. "
    "It builds and combines the trees in a different way from LightGBM.",
    "tabpfn": "A pretrained model for tables. It predicts from labeled training "
    "rows. It does not change its weights.",
    "tabicl-pretrained": "A different pretrained model for tables. Like TabPFN, "
    "it reads labeled training rows and does not change its weights.",
    "tabicl-validation-selected": "Starts from the pretrained TabICLv2. On "
    "validation data, updated weights won for focus and for algorithm. The "
    "original weights won for configuration, so we kept them.",
    "composed": "Uses one method per task, chosen by validation scores. It uses "
    "LightGBM for focus, the fixed rule for algorithm and CatBoost for "
    "configuration.",
}
MODELS.update(
    {
        "residual": ("Kev + trained residual", "#8ff0d4"),
        "tabular-linear": ("Kev prior, linear control", "#cdb4ff"),
        "autosegment": ("CP Anywhere AutoSegment", "#f2a3b3"),
        "tabdpt": ("TabDPT v1.3", "#f0c987"),
        "realmlp": ("RealMLP TD", "#a3c9f9"),
        "tabm": ("TabM", "#d7b8f3"),
        "mitra": ("Mitra-v2", "#f4a698"),
        "nimble": ("Nimble 9B v3 (4-choice prompt)", "#9ad1c0"),
        "nimble2choice": ("Nimble 9B v3 (2-choice prompt)", "#c4e07a"),
        "nimbleft": ("Nimble 9B v3, fine-tuned", "#e8a0d0"),
    }
)
MODEL_DESCRIPTIONS.update(
    {
        "residual": "Adds a small fitted adjustment to the segmentation scores "
        "of the original Kev pointer. We trained the adjustment on pilot fields "
        "only. Then we froze it.",
        "tabular-linear": "The matched comparison without Kev. It uses the same "
        "correction, trained on the same pilot fields. Its extra input is the "
        "measurements, not the Kev scores.",
        "autosegment": "The selector that ships with CP Anywhere. It needs no "
        "training and no reference annotations. It scores candidate "
        "configurations by object count and by confluence balance (how much of "
        "the image the objects cover). Then it picks one classical "
        "configuration for every image. Its image-quality gate had no "
        "calibrated thresholds for these panels, so it kept every field "
        "(coverage 100%). It has no focus rule of its own. Its focus score here "
        "comes from a one-number gate on the FocusScore measurement. We fitted "
        "the gate on the pilot training wells. It is the same rule as the focus "
        "step of the fixed recipe.",
        "tabdpt": "A pretrained model for tables, trained on real tabular data "
        "(Apache-2.0 weights). It reads the training rows when it predicts, and "
        "it looks up the most similar rows. We fitted it on the pilot training "
        "rows only, with the same 11 measurements. Then we froze it. A missing "
        "value (NaN) becomes the median of the training rows. We save it as "
        "safetensors plus JSON, not as a pickle.",
        "realmlp": "RealMLP with tuned defaults from pytabkit (Apache-2.0). It "
        "is a neural network. We trained it on the pilot training rows only, "
        "then froze it. A missing value (NaN) becomes the median of the "
        "training rows. We save it as safetensors plus JSON, not as a pickle.",
        "tabm": "TabM with the library defaults (pytabkit, Apache-2.0). It is an "
        "ensemble of neural networks that share most of their weights. We "
        "trained it on the pilot training rows only, then froze it. A missing "
        "value (NaN) becomes the median of the training rows. We save it as "
        "safetensors plus JSON, not as a pickle.",
        "mitra": "Mitra-v2 (a tabular foundation model with 77 million "
        "parameters, Apache-2.0). It reads the training rows when it predicts. "
        "We fine-tuned it on the pilot training rows with the shipped recipe. "
        "We capped the run at 900 s per task on CPU. This differs from the GPU "
        "recipe. Then we froze it. A missing value (NaN) becomes the median of "
        "the training rows.",
        "nimble": "The shipped Bespoke Nimble 9B v3 model (Qwen3.5-9B plus a "
        "published LoRA adapter). We ran it on one B300 GPU. We did not train "
        "it on the data of this project, and we gave it no worked examples. It reads "
        "the 11 frozen measurements as text and picks the segmentation "
        "algorithm. The prompt offered four choices: two algorithms, each with "
        "a default variant and a tight variant. This project does not have the "
        "variants, so we summed the choices for each algorithm. The "
        "configuration comes from the fixed recipe. We ran it on HeLaCytoNuc "
        "only. That run named three measurements wrongly (see the Nimble "
        "note). We did not save its exact prompt, so we cannot repeat it. "
        "The server used the shipped attention backend. We turned off "
        "flashinfer autotuning and CUDA graphs. With them on, the server did not "
        "start on this cluster.",
        "nimble2choice": "The same Nimble model and measurements, with a new "
        "prompt. The prompt offers only the two algorithms of this project "
        "(components, watershed). The configuration comes from the fixed recipe. "
        "We also ask the model if each field is in focus or out of focus, from "
        "the same measurements. We ran it on every segmentation cohort and on "
        "both focus sets, with the same server settings. Every measurement has "
        "its correct name, in the order of the matrix columns.",
        "nimbleft": "The same Nimble model after we fit two new adapters on the "
        "pilot of this project. One adapter chooses the algorithm. The other "
        "answers the focus question. Then we froze them. We chose the learning "
        "rate and the epoch with pilot validation fields. We did not use the "
        "pilot test fields or the three panels to fit or to choose. It uses "
        "the two-choice prompt and the same server settings. Its configuration "
        "comes from the fixed recipe.",
    }
)
PILOT_MODELS: tuple[str, ...] = (
    "fixed",
    "kev3",
    "heads-only",
    "kev-pointer",
    "lightgbm",
    "catboost",
    "tabpfn",
    "tabicl-pretrained",
    "tabicl-validation-selected",
    "composed",
)
# Arms scored later on the same pilot test fields and the same Aitslab fields.
PILOT_ARMS: tuple[str, ...] = (
    "tabdpt",
    "realmlp",
    "tabm",
    "mitra",
    "residual",
    "tabular-linear",
    "nimble2choice",
    "nimbleft",
)
TABLE_MODELS = (*PILOT_MODELS, *PILOT_ARMS)
NIMBLE_V2 = "coreweave-657"  # served again with the measurements named correctly
GATE_RUN = "coreweave-655/focus-gate.json"
# Where each Nimble arm's pilot focus score is saved; the algorithm scores are in
# the pilot file next to it.
PILOT_FOCUS_FILES = {
    arm: f"{NIMBLE_V2}/pilot-{arm}-focus.json" for arm in ("nimble2choice", "nimbleft")
}
PILOT_ARM_FILES = (
    (
        ("tabdpt", "realmlp", "tabm"),
        "coreweave-567/pilot-tabular-metrics.json",
        "coreweave-567/aits-tabular-metrics.json",
    ),
    (
        ("mitra",),
        "coreweave-570/pilot-mitra-metrics.json",
        "coreweave-570/aits-mitra-metrics.json",
    ),
    (
        ("residual", "tabular-linear"),
        "coreweave-613/pilot-stored-metrics.json",
        "aits-residual/metrics.json",
    ),
    (
        ("nimble2choice",),
        f"{NIMBLE_V2}/pilot-nimble2choice-metrics.json",
        f"{NIMBLE_V2}/aits-nimble2choice-metrics.json",
    ),
    (
        ("nimbleft",),
        f"{NIMBLE_V2}/pilot-nimbleft-metrics.json",
        f"{NIMBLE_V2}/aits-nimbleft-metrics.json",
    ),
)
MITRA_REFIT_CHECK = "coreweave-570/refit-check.json"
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


class Reason(NamedTuple):
    """A cell with no number, and why."""

    text: str
    why: str


class Caveat(NamedTuple):
    """A cell with a number that needs a warning beside it."""

    number: float
    why: str


def _score_cell(value: str | float | tuple[str, float] | Reason | Caveat) -> str:
    if isinstance(value, Caveat):
        return (
            f'<td class="caveat" data-value="{value.number!r}" '
            f'title="{escape(value.why)}">{_number(value.number)}</td>'
        )
    if isinstance(value, Reason):
        return (
            f'<td class="reason" title="{escape(value.why)}">{escape(value.text)}</td>'
        )
    if isinstance(value, tuple):  # text to show, number to sort by
        text, number = value
        return f'<td data-value="{number!r}">{escape(text)}</td>'
    if isinstance(value, float):
        return f'<td data-value="{value!r}">{value:.5f}</td>'
    return f"<td>{escape(str(value))}</td>"


def _table(
    title: str,
    headings: tuple[str, ...],
    rows: Iterable[Iterable[str | float | tuple[str, float] | Reason | Caveat]],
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


REPO = "https://github.com/d33bs/morphcerna/blob/main"
KEV = ("Kev code", "https://github.com/jaredpalmer/kev")
KEV_MODEL = ("Kev-0.8B model card", "https://huggingface.co/jaredpalmer/kev-0.8b")
QWEN_BASE = (
    "Qwen3.5-0.8B-Base",
    "https://huggingface.co/Qwen/Qwen3.5-0.8B-Base",
)
METHODS = ("morphcerna methods", f"{REPO}/docs/src/methodology.md")
TABICL = ("TabICL code", "https://github.com/soda-inria/tabicl")
TABICL_PAPER = ("TabICLv2 paper", "https://arxiv.org/abs/2602.11139")
PYTABKIT = ("pytabkit code", "https://github.com/dholzmueller/pytabkit")
NIMBLE = ("Nimble code", "https://github.com/bespokelabsai/nimble")
NIMBLE_MODEL = (
    "Bespoke-Nimble-9B-v3 model card",
    "https://huggingface.co/bespokelabs/Bespoke-Nimble-9B-v3",
)
# Each link opens the code, model page or paper that explains the model.
MODEL_LINKS: dict[str, tuple[tuple[str, str], ...]] = {
    "fixed": (METHODS,),
    "kev3": (KEV, KEV_MODEL, QWEN_BASE),
    "heads-only": (KEV, KEV_MODEL, QWEN_BASE),
    "kev-pointer": (KEV, KEV_MODEL, QWEN_BASE),
    "lightgbm": (
        ("LightGBM code", "https://github.com/lightgbm-org/LightGBM"),
        (
            "LightGBM paper",
            "https://proceedings.neurips.cc/paper_files/paper/2017/hash/"
            "6449f44a102fde848669bdd9eb6b76fa-Abstract.html",
        ),
    ),
    "catboost": (
        ("CatBoost code", "https://github.com/catboost/catboost"),
        ("CatBoost paper", "https://arxiv.org/abs/1706.09516"),
    ),
    "tabpfn": (
        ("TabPFN code", "https://github.com/PriorLabs/TabPFN"),
        ("TabPFN paper", "https://doi.org/10.1038/s41586-024-08328-6"),
    ),
    "tabicl-pretrained": (TABICL, TABICL_PAPER),
    "tabicl-validation-selected": (TABICL, TABICL_PAPER, METHODS),
    "composed": (METHODS,),
    "residual": (
        KEV,
        ("Residual code", f"{REPO}/experiments/pointer_residual.py"),
    ),
    "tabular-linear": (("Residual code", f"{REPO}/experiments/pointer_residual.py"),),
    "autosegment": (("CP Anywhere code", "https://github.com/WayScience/cp-anywhere"),),
    "tabdpt": (
        (
            "TabDPT code",
            "https://github.com/layer6ai-labs/TabDPT-inference",
        ),
        ("TabDPT paper", "https://arxiv.org/abs/2410.18164"),
    ),
    "realmlp": (PYTABKIT, ("RealMLP paper", "https://arxiv.org/abs/2407.04491")),
    "tabm": (
        ("TabM code", "https://github.com/yandex-research/tabm"),
        PYTABKIT,
        ("TabM paper", "https://arxiv.org/abs/2410.24210"),
    ),
    "mitra": (
        (
            "Mitra code in AutoGluon",
            "https://github.com/autogluon/autogluon/tree/master/tabular/src/"
            "autogluon/tabular/models/mitra",
        ),
        (
            "Mitra-v2 model card",
            "https://huggingface.co/autogluon/mitra-classifier-2",
        ),
        ("Mitra-v2 paper", "https://arxiv.org/abs/2609.04540"),
    ),
    "nimble": (NIMBLE, NIMBLE_MODEL),
    "nimble2choice": (NIMBLE, NIMBLE_MODEL),
    "nimbleft": (
        NIMBLE,
        NIMBLE_MODEL,
        ("Fine-tuning code", f"{REPO}/experiments/nimble_finetune.py"),
    ),
}


HF_REPO = "https://huggingface.co/d33bs/morphcerna"
MODELS_OF_SAFE = {"realmlp": "RealMLP TD", "tabm": "TabM", "tabdpt": "TabDPT v1.3"}
# Folder in the Hugging Face repository that holds each model's trained files.
# Left out: models whose weights are upstream's (pretrained TabICL, shipped Nimble),
# the library-only AutoSegment, and the mix, which is three other models. TabDPT's
# folder holds our context rows only; its weights are upstream's.
HF_FOLDERS = {
    "fixed": "fixed",
    "lightgbm": "lightgbm",
    "catboost": "catboost",
    "tabpfn": "tabpfn-context",
    "kev3": "kev-fine-tuned",
    "heads-only": "kev-frozen-backbone",
    "kev-pointer": "kev-pointer",
    "residual": "kev-residual",
    "tabular-linear": "kev-residual",
    "tabicl-validation-selected": "tabicl-fine-tuned",
    "realmlp": "realmlp",
    "tabm": "tabm",
    "tabdpt": "tabdpt",
    "mitra": "mitra-results",
    "nimbleft": "nimble-fine-tuned-adapter",
}


def _model_links(model: str) -> str:
    links = list(MODEL_LINKS[model])
    if model in HF_FOLDERS:
        links.append(
            (
                "Trained files on Hugging Face",
                f"{HF_REPO}/tree/main/{HF_FOLDERS[model]}",
            )
        )
    anchors = " · ".join(
        f'<a href="{escape(url, quote=True)}">{escape(label)}</a>'
        for label, url in links
    )
    return f'<span class="links">Learn more: {anchors}</span>'


def _model_definitions() -> str:
    items = "".join(
        f"<dt>{escape(label)}</dt>"
        f"<dd>{escape(MODEL_DESCRIPTIONS[model])} {_model_links(model)}</dd>"
        for model, (label, _) in MODELS.items()
    )
    return f"<dl>{items}</dl>"


def _pilot_components(
    score: dict,
) -> tuple[float | None, float, float, float | None]:
    seg = score[SEG]
    algorithm = float(seg["mean_oracle_f1"] - seg["algorithm_regret"])
    configuration = float(seg["parameter_mean_f1"])
    if QC not in score:  # Nimble chooses the algorithm only; it has no focus step.
        return None, algorithm, configuration, None
    focus = float(score[QC]["overall"]["macro_f1"])
    return focus, algorithm, configuration, mean((focus, algorithm, configuration))


def _overall_table(scores: dict) -> str:
    rows = [
        (MODELS[key][0], *_pilot_components(score))
        for key, score in scores.items()
        if key in TABLE_MODELS
    ]
    rows.sort(key=lambda row: (row[-1] is None, -(row[-1] or 0.0), row[0]))
    table = _table(
        "Pilot: one score across all three tasks",
        (
            "Model",
            "Focus macro F1",
            "Algorithm F1",
            "Configuration F1",
            "Overall score ↑",
        ),
        [tuple("—" if value is None else value for value in row) for row in rows],
        sort_column=4,
    )
    if any(row[-1] is None for row in rows):
        table += (
            "<p>A dash means the model has no focus step, so it has no "
            "three-task score.</p>"
        )
    return table


def _focus_table(scores: dict, extra: dict | None = None) -> str:
    scores = {**scores, **(extra or {})}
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
            if (model in TABLE_MODELS or model in (extra or {})) and QC in score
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
                (
                    MODELS[model][0],
                    *(_number(score[key]) for key in keys),
                )
                for model, score in scores.items()
                if model in TABLE_MODELS
            ),
        )
        for cohort, scores in (
            ("Pilot · BBBC039v1", pilot),
            ("Independent test · Aitslab-bioimaging1", external),
        )
    )


def _autosegment_arm(payload: dict, fixed: dict) -> dict:
    """Convert the AutoSegment receipt into one comparable chain arm."""
    per_field = payload["instance_f1"]
    rows = []
    for row in fixed["per_field"]:
        if row["image_id"] not in per_field:
            raise ValueError("AutoSegment receipt misses a reference field")
        rows.append({**row, "instance_f1": per_field[row["image_id"]]})
    values = [row["instance_f1"] for row in rows]
    baseline = [f["instance_f1"] for f in fixed["per_field"]]
    return {
        "chain_mean_f1": float(np.mean(values)),
        "paired_delta_vs_fixed": float(np.mean(np.asarray(values) - baseline)),
        "per_field": rows,
    }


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


def _fresh_chain_table(scores: dict, title: str) -> str:
    return _table(
        title,
        (
            "Model",
            "Chain F1 ↑",
            "Δ vs. fixed",
            "Better / same / worse",
        ),
        (
            (
                MODELS[model][0],
                _number(score["chain_mean_f1"]),
                f"{score['paired_delta_vs_fixed']:+.3f}",
                " / ".join(map(str, (pair["gain"], pair["tie"], pair["loss"]))),
            )
            for model, result in scores.items()
            for score in [result.copy()]
            for pair in [_paired(score, scores["fixed"])]
        ),
    )


def _autosegment_table(runs: Path) -> str:
    panels = (
        ("coreweave-426", "BBBC038v1"),
        ("coreweave-412", "HeLaCytoNuc"),
        ("coreweave-430", "Kromp · S-BSST265"),
    )
    rows = []
    for run, label in panels:
        payload = _json(runs / run / "autosegment.json")
        rows.append(
            (
                label,
                _number(payload["mean_instance_f1"]),
                f"{100 * payload['decision_coverage']:.0f}%",
                str(payload["n_scored"]),
                f"{payload['elapsed_seconds']:.0f}",
            )
        )
    return _table(
        "Shipped AutoSegment selector, scored with the same instance F1",
        ("Panel", "AutoSegment nuclei F1 ↑", "Coverage", "Fields", "Seconds"),
        rows,
        sort_column=1,
    )


def _lsfm_merged(runs: Path) -> dict:
    scores = _json(runs / "coreweave-385/panel/metrics.json")["scores"]
    foundation = _json(runs / "coreweave-453/lsfm-foundation.json")["scores"]
    mitra = _json(runs / "coreweave-483/lsfm-mitra.json")["scores"]
    added = _json(runs / FILL_RUNS["lsfm"] / "fill-metrics.json")["scores"]
    nimble = _json(runs / NIMBLE_V2 / "lsfm-focus.json")["scores"]
    gate = _json(runs / GATE_RUN)["light_sheet"]
    gated = {
        "models": {"autosegment": gate["scores"]},
        "defocus_errors": {"autosegment": gate["defocus_errors"]},
    }
    later = (foundation, mitra, added, nimble, gated)
    return {
        **scores,
        "models": {
            **scores["models"],
            **{k: v for s in later for k, v in s["models"].items()},
        },
        "defocus_errors": {
            **scores["defocus_errors"],
            **{k: v for s in later for k, v in s["defocus_errors"].items()},
        },
    }


def _lsfm_table(runs: Path) -> str:
    merged = _lsfm_merged(runs)
    return _table(
        "Independent light-sheet z-sweep: frozen focus models",
        (
            "Model",
            "Focus macro F1 ↑",
            "Out-of-focus Brier ↓",
            "Argmax focus error (µm) ↓",
        ),
        (
            (
                MODELS[model][0],
                _number(score["macro_f1"]),
                _number(score["brier_multiclass"]),
                _number(mean(errors)),
            )
            for model, score in merged["models"].items()
            for errors in [merged["defocus_errors"].get(model, [float("nan")])]
            if model in MODELS
        ),
        sort_column=1,
    )


SUMMARY_CHAIN_COHORTS = (
    ("pilot", "Pilot chain F1"),
    ("aitslab", "Aitslab chain F1"),
    ("kromp", "Kromp chain F1"),
    ("bbbc038", "BBBC038 chain F1"),
    ("helacytonuc", "HeLaCytoNuc chain F1"),
)


FOOTPRINT_SIZES = "coreweave-581/sizes.json"
FOOTPRINT_PEAKS = (
    "coreweave-581/peaks.jsonl",
    "coreweave-582/peaks.jsonl",
    "coreweave-583/peaks.jsonl",
)
# RealMLP, TabM and TabDPT were measured again from their pickle-free files; the
# first measurements, from the pickles, stay in the files above for comparison.
SAFE_SIZES = "coreweave-698/sizes.json"
SAFE_PEAKS = "coreweave-698/peaks.jsonl"
SAFE_EXPORT = "coreweave-697/models/export-receipt.json"
SAFE_VERIFY = "coreweave-697/verify/verify-receipt.json"
SAFE_FAMILIES = ("realmlp", "tabm", "tabdpt")
TABICL_WEIGHTS = "coreweave-581/tabicl-weights.json"
NIMBLE_GPU = "coreweave-569/nimble-gpu.json"
# Models whose memory is read from earlier receipts of fresh CPU processes.
KEV_TIMINGS = {
    "kev3": "coreweave-263/benchmark/kev-test.timing.json",
    "heads-only": "coreweave-272/control.timing.json",
}
POINTER_PROXIES = ("residual", "tabular-linear")  # reuse the pointer's forward pass


KB, MB, GB = 1e3, 1e6, 1e9


def _size_text(size: float) -> str:
    if size < MB:
        return f"{size / KB:.0f} KB"
    if size < GB:
        return f"{size / MB:.0f} MB"
    return f"{size / GB:.1f} GB"


def _peaks(
    runs: Path, files: Iterable[str] = FOOTPRINT_PEAKS
) -> dict[tuple[str, str], int]:
    """Read the peak memory of each fresh worker process, by model and task."""
    found: dict[tuple[str, str], int] = {}
    for relative in files:
        for line in (runs / relative).read_text().splitlines():
            if not line.startswith("{"):  # Mitra's log lines share the file
                continue
            row = json.loads(line)
            found[row["family"], row["task"]] = row["peak_rss_bytes"]
    return found


def _worst(peaks: dict[tuple[str, str], int], family: str, tasks: Iterable[str]) -> int:
    return max(peaks[family, task] for task in tasks)


def _memory(runs: Path, selected: dict[str, str]) -> dict[str, tuple[int, str]]:
    """Peak memory per model: bytes and the device the number was measured on."""
    peaks = _peaks(runs)
    memory: dict[str, tuple[int, str]] = {}
    memory["mitra"] = (_worst(peaks, "mitra", TASKS), "RAM")
    safe = _peaks(runs, (SAFE_PEAKS,))
    for family in SAFE_FAMILIES:
        memory[family] = (_worst(safe, family, TASKS), "RAM")
    memory["tabicl-pretrained"] = (_worst(peaks, "tabicl-pretrained", TASKS), "RAM")
    # Validation kept the fitted weights for two tasks and the original for the third.
    memory["tabicl-validation-selected"] = (
        max(
            peaks["tabicl-finetuned", "image_qc"],
            peaks["tabicl-finetuned", "algorithm_selection"],
            peaks["tabicl-pretrained", "parameter_configuration"],
        ),
        "RAM",
    )
    memory["kev-pointer"] = (peaks["kev-pointer", "all"], "RAM")
    for proxy in POINTER_PROXIES:
        memory[proxy] = memory["kev-pointer"]
    timings = _json(runs / "coreweave-263/benchmark/metrics.json")["timings"]
    for family, timing in timings.items():
        memory[family] = (timing["peak_rss_bytes"], "RAM")
    for family, relative in KEV_TIMINGS.items():
        memory[family] = (_json(runs / relative)["peak_rss_bytes"], "RAM")
    receipt = _json(runs / "coreweave-431/autosegment.json")
    memory["autosegment"] = (receipt["peak_memory_kib"] * 1024, "RAM")
    amounts = {value["weights_gpu_gb"] for value in _json(runs / NIMBLE_GPU).values()}
    if len(amounts) != 1:
        raise ValueError("the two Nimble servers loaded different amounts of weights")
    for name in ("nimble", "nimble2choice", "nimbleft"):
        memory[name] = (round(next(iter(amounts)) * 1e9), "GPU")
    # The validation-selected mix runs one model per task.
    chosen = set(selected.values())
    memory["composed"] = (max(memory[model][0] for model in chosen), "RAM")
    return memory


def _footprints(runs: Path, selected: dict[str, str]) -> dict[str, dict]:
    """Storage and peak memory for every model that has both measured."""
    sizes = _json(runs / FOOTPRINT_SIZES)
    storage = {model: value["bytes"] for model, value in sizes.items()}
    for family, value in _json(runs / SAFE_SIZES).items():
        storage[family] = value["bytes"]
    chosen = set(selected.values())
    storage["composed"] = sum(storage[model] for model in chosen)
    memory = _memory(runs, selected)
    return {
        model: {"storage": storage[model], "memory": memory[model]}
        for model in storage
        if model in memory
    }


def _scientific(value: float) -> str:
    return "0" if value == 0 else f"{value:.1e}"


def _safe_rows(runs: Path) -> dict[str, dict]:
    """What the pickle-free files weigh and how far they are from the pickles."""
    export = _json(runs / SAFE_EXPORT)
    verify = _json(runs / SAFE_VERIFY)
    if verify["pickle_library_imported"]:
        raise ValueError("the pickle-free check imported the pickle library")
    old_sizes = _json(runs / FOOTPRINT_SIZES)
    new_sizes = _json(runs / SAFE_SIZES)
    old_peaks = _peaks(runs)
    new_peaks = _peaks(runs, (SAFE_PEAKS,))
    rows = {}
    for family in SAFE_FAMILIES:
        compared = [
            task_result
            for panel in verify["panels"].values()
            for task_result in panel[family]["compared_with_pickle"].values()
        ]
        same = [
            abs(
                panel[family].get("chain_f1", panel[family].get("macro_f1"))
                - panel[family].get(
                    "chain_f1_from_pickle", panel[family].get("macro_f1_from_pickle")
                )
            )
            <= SAME_SCORE
            for panel in verify["panels"].values()
        ]
        context = [entry for entry in export if entry["family"] == family]
        rows[family] = {
            "disk": new_sizes[family]["bytes"],
            "files": sum(entry["safetensors_bytes"] for entry in context),
            "disk_pickle": old_sizes[family]["bytes"],
            "memory": _worst(new_peaks, family, TASKS),
            "memory_pickle": _worst(old_peaks, family, TASKS),
            "difference": max(entry["max_abs_difference"] for entry in compared),
            "flips": sum(entry["argmax_flips"] for entry in compared),
            "rows": sum(entry["rows"] for entry in compared),
            "panels_same": sum(same),
            "panels": len(same),
        }
    return rows


def _safe_table(runs: Path) -> str:
    """The three models whose pickles were replaced, before and after."""
    rows = _safe_rows(runs)
    return _table(
        "Pickle-free files compared with the pickles they replace",
        (
            "Model",
            "Disk, safetensors",
            "Disk, pickle",
            "Peak memory, safetensors",
            "Peak memory, pickle",
            "Largest probability difference",
            "Changed choices",
            "Panel scores identical",
        ),
        (
            (
                MODELS_OF_SAFE[family],
                (_size_text(row["disk"]), float(row["disk"])),
                (_size_text(row["disk_pickle"]), float(row["disk_pickle"])),
                (f"{_size_text(row['memory'])} RAM", float(row["memory"])),
                (
                    f"{_size_text(row['memory_pickle'])} RAM",
                    float(row["memory_pickle"]),
                ),
                (_scientific(row["difference"]), float(row["difference"])),
                f"{row['flips']} of {row['rows']}",
                f"{row['panels_same']} of {row['panels']}",
            )
            for family, row in rows.items()
        ),
    )


def _safe_rescore_table(runs: Path) -> str:
    """Each frozen panel scored again from the pickle-free files."""
    verify = _json(runs / SAFE_VERIFY)
    names = {
        "kromp": "Kromp chain F1",
        "bbbc038": "BBBC038 chain F1",
        "helacytonuc": "HeLaCytoNuc chain F1",
        "lsfm": "Light-sheet focus macro F1",
    }
    rows = []
    for panel, label in names.items():
        for family in SAFE_FAMILIES:
            entry = verify["panels"][panel][family]
            new = entry.get("chain_f1", entry.get("macro_f1"))
            old = entry.get("chain_f1_from_pickle", entry.get("macro_f1_from_pickle"))
            rows.append((f"{MODELS_OF_SAFE[family]}: {label}", new, old, new - old))
    return _table(
        "The frozen panels, scored again from the pickle-free files",
        ("Model and panel", "Score, safetensors", "Score, pickle", "Difference"),
        rows,
    )


def _safe_note(runs: Path) -> str:
    """Say what was done, what it proves, and what it does not."""
    rows = _safe_rows(runs)
    fields = rows["realmlp"]["rows"]
    worst = max(row["difference"] for row in rows.values())
    flips = sum(row["flips"] for row in rows.values())
    same = all(row["panels_same"] == row["panels"] for row in rows.values())
    if flips or not same:
        raise ValueError("the pickle-free files do not reproduce the pickles")
    dpt = rows["tabdpt"]
    return (
        "<p>A Python pickle can run code when you open it. For this reason, the "
        "fitted files of RealMLP, TabM and TabDPT were not safe to share. We now "
        "save each fitted model as two files. A <code>.safetensors</code> file "
        "holds the numbers. A <code>.json</code> file holds the settings in plain "
        "text. These files load without pytabkit. The check process never "
        "imported it.</p>"
        "<p>We predicted the four frozen panels from the new files alone. Then "
        f"we compared the results with the predictions of the pickles for "
        f"{fields} rows per model. The largest difference in any probability was "
        f"{_scientific(worst)}. No choice changed, and every panel score is "
        "identical.</p>"
        "<p>RealMLP and TabM need only NumPy to run. Their peak memory fell "
        f"from {_size_text(rows['realmlp']['memory_pickle'])} to "
        f"{_size_text(rows['realmlp']['memory'])} (RealMLP) and from "
        f"{_size_text(rows['tabm']['memory_pickle'])} to "
        f"{_size_text(rows['tabm']['memory'])} (TabM).</p>"
        "<p>The TabDPT files hold only the context rows. Its weights belong to "
        "the upstream project (Apache-2.0), and we do not copy them. The file "
        "records the hash of the upstream weights, and the loader refuses a "
        f"different file. The disk size of TabDPT ({_size_text(dpt['disk'])}) "
        "counts that upstream file once. Each of the three pickles held its own "
        "copy.</p>"
        f'<p>The files are in the <a href="{HF_REPO}">Hugging Face '
        "repository</a>, with the loader in <code>code/safe_weights.py</code>. "
        "We removed the old pickles from it.</p>"
    )


def _footprint_cells(footprint: dict | None) -> tuple:
    if footprint is None:
        return ("—", "—")
    memory, device = footprint["memory"]
    return (
        (_size_text(footprint["storage"]), float(footprint["storage"])),
        (f"{_size_text(memory)} {device}", float(memory)),
    )


def _footprint_note(runs: Path, footprints: dict) -> str:
    """Explain the Storage and Peak memory columns from the saved measurements."""
    weights = _json(runs / TABICL_WEIGHTS)
    kept = {size for name, size in weights.items() if "fitted" in name}
    reserve = _json(runs / NIMBLE_GPU)["shipped"]["kv_cache_reserved_gb"]
    largest = max(
        _json(runs / run / "autosegment.json")["peak_memory_kib"] * 1024
        for run in ("coreweave-412", "coreweave-426", "coreweave-430", "coreweave-431")
    )
    pointer = _size_text(footprints["kev-pointer"]["memory"][0])
    text = (
        "<p>Storage is the size of the files that a model loads to make "
        "predictions. These are the weights, the fitted files and the rows of "
        "context that the model reads. It does not count training data or Python "
        "packages.</p>"
        "<p>Peak memory is the most memory that a fresh process uses when it "
        "loads the model and predicts the pilot test rows for one task. The "
        "table shows the largest of the three tasks. Models that run on a GPU "
        "show GPU memory, not RAM. These numbers are measurements, not minimum "
        "requirements.</p>"
    )
    text += (
        "<p>The memory of Nimble is the GPU memory that its weights use, as the "
        "SGLang server logged it. SGLang also reserves about "
        f"{reserve:.0f} GB for its cache by default. Nimble does not need that "
        "cache to run.</p>"
    )
    if len(kept) == 1:
        text += (
            "<p>The fine-tuned TabICL checkpoints take more disk space than the "
            "pretrained one, because they also store training state. Their "
            f"weights alone are {_size_text(next(iter(kept)))} each. This is the "
            "same size as the pretrained weights.</p>"
        )
    text += (
        "<p>Kev + trained residual and Kev prior, linear control use the "
        "prediction code of the original Kev pointer. They show its memory "
        f"({pointer}). We did not measure their own memory.</p>"
        "<p>The storage of AutoSegment is the cp-anywhere package, without the "
        "libraries that it uses. Its memory is for the pilot fields. The memory "
        f"grows with the image size, up to {_size_text(largest)} on the largest "
        "panel.</p>"
        "<p>The validation-selected mix runs one model per task. Its storage is "
        "the sum of those models. Its memory is the largest of them.</p>"
    )
    return text


def _autosegment_three_task(runs: Path, chain_f1: float) -> Caveat:
    """AutoSegment has a focus gate and a segmentation score, nothing in between."""
    gate = _json(runs / GATE_RUN)
    focus = gate["pilot_test"]["overall"]["macro_f1"]
    return Caveat(
        mean((focus, chain_f1)),
        "Two parts, not three: the mean of the focus gate's macro F1 "
        f"({_number(focus)}) and AutoSegment's nucleus F1 ({_number(chain_f1)}). "
        "It has no separate algorithm or configuration choice.",
    )


def _gaps_note(runs: Path) -> str:
    """Explain the cells that were filled in later and the ones that cannot be."""
    aitslab = _json(runs / FILL_RUNS["aitslab"] / "fill-metrics.json")
    checks = aitslab["checks_max_prediction_difference"]
    known = aitslab["known_differences"]
    exact = max(value for name, value in checks.items() if name not in known)
    stored = _json(runs / "aits-transfer-verified/metrics.json")["results"]["tabpfn"]
    again = aitslab["results"]["tabpfn"]
    same = abs(stored["chain_mean_f1"] - again["chain_mean_f1"]) < SAME_SCORE
    note = (
        "<p>Every cell holds a score or gives the reason why it cannot. The "
        "words <em>not run</em> mean this: we ran the four-choice Nimble prompt "
        "only on HeLaCytoNuc, and we did not save its exact wording. We cannot "
        "repeat it on the other cohorts. The two-choice Nimble rows replace it. "
        "Point at a cell to read its reason.</p>"
        "<p>Nimble answers two questions: which algorithm, and in focus or out "
        "of focus. Its three-task score uses the configuration of the fixed "
        "recipe.</p>"
        "<p>AutoSegment has no focus rule of its own, so it gets a one-number "
        "gate on the focus score. We fitted the gate on the pilot training "
        "wells. The gate chose the same threshold as the focus step of the "
        "fixed recipe. As a result, the focus scores of AutoSegment equal the "
        "focus scores of the fixed recipe. The three-task score of AutoSegment "
        "has only two parts: the gate and its nucleus F1. The table marks this. "
        "Point at the cell to read how.</p>"
        "<p>We added models to cohorts that they had not run on, with the same "
        "procedure as before. First, we ran the procedure again on Aitslab, "
        "where we already had stored predictions. Kev fine-tuned, Kev frozen "
        "backbone and both TabICL models matched the stored predictions to "
        f"within {exact:.0e}.</p>"
        "<p>TabPFN did not match. Its new run differs from the stored "
        f"predictions by up to {known['tabpfn']:.3f} in probability"
        f"{', but the chain F1 is the same' if same else ', and the chain F1 changed'}"
        f" ({_number(stored['chain_mean_f1'])} stored, "
        f"{_number(again['chain_mean_f1'])} new run). We did not find the "
        "cause. The same TabPFN procedure does reproduce the stored pilot "
        "predictions exactly. So Kromp, BBBC038v1 and HeLaCytoNuc use the new "
        "run, and Aitslab keeps its stored TabPFN.</p>"
        "<p>An earlier run scored Kev + trained residual and Kev prior, linear "
        "control on the pilot test fields, with the same frozen correction. We "
        "had looked at those test fields before. Treat these two rows as "
        "diagnostic. On Aitslab, we applied the same frozen correction with no "
        "refitting.</p>"
    )
    return note


def _summary_inputs(
    pilot: dict,
    pilot_seg: dict,
    external: dict,
    panel_scores: dict[str, dict],
    arms: dict,
) -> tuple[dict, dict]:
    """Collect each model's three-task score and its chain F1 on every cohort."""
    chain = {
        "pilot": {model: score["chain_mean_f1"] for model, score in pilot_seg.items()},
        "aitslab": {model: s["chain_mean_f1"] for model, s in external.items()},
    }
    for name, scores in panel_scores.items():
        scored = {**scores, "autosegment": arms[name]}
        chain[name] = {model: s["chain_mean_f1"] for model, s in scored.items()}
    three_task = {
        model: _pilot_components(score)[3]
        for model, score in pilot.items()
        if model in TABLE_MODELS
    }
    return three_task, chain


# The total score: half the overall score, a quarter storage, a quarter memory.
TOTAL_WEIGHTS = {"score": 0.5, "storage": 0.25, "memory": 0.25}


def _cost_credit(costs: dict[str, float]) -> dict[str, float]:
    """1 for the smallest cost and 0 for the largest, on a log scale."""
    if not costs:
        return {}
    if any(cost <= 0 for cost in costs.values()):
        raise ValueError("a cost must be a positive size")
    logs = {key: math.log10(cost) for key, cost in costs.items()}
    low, high = min(logs.values()), max(logs.values())
    if high == low:
        return dict.fromkeys(logs, 1.0)
    return {key: 1 - (value - low) / (high - low) for key, value in logs.items()}


def _total_scores(three_task: dict, footprints: dict) -> dict:
    """Overall score, storage and peak memory in one number per model.

    Only models with both a three-task score and a measured size get one. The
    credits are relative to the other models in that set.
    """
    keys = [
        key for key in MODELS if key in footprints and three_task.get(key) is not None
    ]
    storage = _cost_credit({key: footprints[key]["storage"] for key in keys})
    memory = _cost_credit({key: footprints[key]["memory"][0] for key in keys})
    totals: dict[str, float | Caveat] = {}
    for key in keys:
        overall = three_task[key]
        number = overall.number if isinstance(overall, Caveat) else overall
        total = (
            TOTAL_WEIGHTS["score"] * number
            + TOTAL_WEIGHTS["storage"] * storage[key]
            + TOTAL_WEIGHTS["memory"] * memory[key]
        )
        totals[key] = (
            Caveat(total, overall.why) if isinstance(overall, Caveat) else total
        )
    return totals


def _total_cell(model: str, totals: dict, three_task: dict) -> str | Reason | Caveat:
    if model in totals:
        total = totals[model]
        return total if isinstance(total, Caveat) else _number(total)
    if three_task.get(model) is None:
        return _summary_cell(model, "three_task", None)  # not run, with its reason
    return Reason("—", "No storage or memory was measured for this model.")


def _total_note(three_task: dict, footprints: dict) -> str:
    keys = list(_total_scores(three_task, footprints))
    low = {
        "storage": min(footprints[key]["storage"] for key in keys),
        "memory": min(footprints[key]["memory"][0] for key in keys),
    }
    high = {
        "storage": max(footprints[key]["storage"] for key in keys),
        "memory": max(footprints[key]["memory"][0] for key in keys),
    }
    share = {name: f"{weight:.0%}" for name, weight in TOTAL_WEIGHTS.items()}
    return (
        "<p>The total score puts the overall score, the storage and the peak "
        f"memory into one number. It is {share['score']} the pilot three-task "
        f"score, {share['storage']} a storage credit and {share['memory']} a "
        "memory credit. Higher is better.</p>"
        "<p>The smallest storage gets a credit of 1 and the largest gets 0. "
        "The credit for the sizes in between follows a log scale, so each step "
        "of ten times more storage costs the same. Storage runs from "
        f"{_size_text(low['storage'])} to {_size_text(high['storage'])}. The "
        "memory credit works the same way. Peak memory runs from "
        f"{_size_text(low['memory'])} to {_size_text(high['memory'])}.</p>"
        "<p>The credits compare only the models in this table. The total score "
        "changes if we add a model with a new smallest or largest size. The "
        "weights are our choice, and other weights give another order. The "
        "table treats GPU memory (Nimble) and RAM as the same kind of number. "
        "A small model with a middle score can beat a large model with a top "
        "score. The AutoSegment total uses its two-part score. Models with no "
        "overall score have no total score.</p>"
    )


# Twenty colours picked to be far apart from each other (CIELAB distance of at
# least 28) and to stand out against the dark page. One per model in the plots.
PLOT_COLORS = (
    "#fac32e",
    "#ec2efa",
    "#2ec3fa",
    "#2efa2e",
    "#fb607f",
    "#2efac3",
    "#d69af4",
    "#e9c5a5",
    "#baef6c",
    "#fa722e",
    "#2e8dfa",
    "#a5e9e0",
    "#fb60c7",
    "#fafa2e",
    "#e9a5c0",
    "#3eea77",
    "#fcee92",
    "#d48754",
    "#aae9a5",
    "#a5aee9",
)
PLOT_TASKS = (
    ("overall", "Overall score"),
    ("focus", "Focus macro F1"),
    ("algorithm", "Algorithm F1"),
    ("configuration", "Configuration F1"),
)


def _plot_data(
    pilot: dict, three_task: dict, footprints: dict, gate: dict | None = None
) -> dict:
    """Points for the 2D plots: one model per point, with its scores and cost.

    Each plot puts a score against storage or against peak memory. The same
    models appear in every plot; a model without a score for a task is left out
    of that plot. Every number is read from the tables, except the total score,
    which comes from the same function as the table's total column.
    """
    gate = gate or {}
    totals = _total_scores(three_task, footprints)
    models = []
    keys = [
        key
        for key in MODELS
        if key in footprints and (key in pilot or key in gate) and key in three_task
    ]
    if len(keys) > len(PLOT_COLORS):
        raise ValueError("more models than plot colours")
    for key, color in zip(keys, PLOT_COLORS, strict=False):
        focus = algorithm = configuration = None
        if key in pilot:
            focus, algorithm, configuration, _ = _pilot_components(pilot[key])
        elif key in gate:
            focus = float(gate[key]["overall"]["macro_f1"])
        overall = three_task[key]
        note = ""
        if isinstance(overall, Caveat):
            note, overall = overall.why, overall.number
        memory, device = footprints[key]["memory"]
        storage = footprints[key]["storage"]
        models.append(
            {
                "key": key,
                "label": MODELS[key][0],
                "color": color,
                "scores": {
                    "overall": overall,
                    "focus": focus,
                    "algorithm": algorithm,
                    "configuration": configuration,
                },
                "total": _value_of(totals[key]),
                "storage": storage,
                "storage_text": _size_text(storage),
                "memory": memory,
                "memory_text": f"{_size_text(memory)} {device}",
                "gpu": device == "GPU",
                "note": note,
            }
        )
    return {"tasks": [list(task) for task in PLOT_TASKS], "models": models}


def _plot_json(data: dict) -> str:
    """JSON that is safe to place inside a script element."""
    text = json.dumps(data, allow_nan=False, separators=(",", ":"))
    return text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


NOT_REPEATABLE = (
    "The four-choice prompt was only run on HeLaCytoNuc. Its exact wording was "
    "not saved, so it cannot be repeated on this cohort. The two-choice rows "
    "replace it."
)
# Cells that cannot hold a number, with the reason. Every other cell must.
NO_NUMBER: dict[str, dict[str, tuple[str, str]]] = {
    "nimble": dict.fromkeys(
        ("three_task", "pilot", "aitslab", "kromp", "bbbc038", "light_sheet"),
        ("not run", NOT_REPEATABLE),
    ),
}


def _value_of(cell: float | Caveat | None) -> float:
    """The number in a summary cell, for ordering; no number sorts last."""
    if isinstance(cell, Caveat):
        return cell.number
    return cell or 0.0


def _summary_cell(
    model: str, column: str, value: float | Caveat | None
) -> str | Reason | Caveat:
    if isinstance(value, Caveat):
        return value
    if value is not None:
        return _number(value)
    reason = NO_NUMBER.get(model, {}).get(column)
    if reason is None:
        raise ValueError(f"{model} has no {column} score and no stated reason")
    return Reason(*reason)


def _summary_table(
    three_task: dict, chain: dict, light_sheet: dict, footprints: dict
) -> str:
    """One row per model and one column per cohort; empty cells say why."""
    focus = {model: score["macro_f1"] for model, score in light_sheet.items()}
    totals = _total_scores(three_task, footprints)
    rows = []
    for model in MODELS:
        scores = [chain[cohort].get(model) for cohort, _ in SUMMARY_CHAIN_COHORTS]
        cohorts = sum(value is not None for value in (*scores, focus.get(model)))
        if cohorts:
            values = [three_task.get(model), *scores, focus.get(model)]
            rows.append((model, values, cohorts))
    columns = (
        "three_task",
        *(cohort for cohort, _ in SUMMARY_CHAIN_COHORTS),
        "light_sheet",
    )
    rows.sort(key=lambda row: (-row[2], -_value_of(row[1][0]), MODELS[row[0]][0]))
    return _table(
        "All cohorts in one table",
        (
            "Model",
            "Pilot three-task score",
            *(label for _, label in SUMMARY_CHAIN_COHORTS),
            "Light-sheet focus macro F1",
            "Cohorts scored (of 6)",
            "Storage",
            "Peak memory",
            "Total score (with storage and memory)",
        ),
        (
            (
                MODELS[model][0],
                *(
                    _summary_cell(model, column, value)
                    for column, value in zip(columns, values, strict=True)
                ),
                str(cohorts),
                *_footprint_cells(footprints.get(model)),
                _total_cell(model, totals, three_task),
            )
            for model, values, cohorts in rows
        ),
        sort_column=8,  # Cohorts scored: how the rows are ordered
    )


def _autosegment_arms(runs: Path, fixed_by_panel: dict[str, dict]) -> dict:
    """Score the AutoSegment receipt against each panel's fixed recipe."""
    runs_for = {
        "coreweave-431": "pilot",
        "coreweave-430": "kromp",
        "coreweave-426": "bbbc038",
        "coreweave-412": "helacytonuc",
        AITS_AUTOSEGMENT: "aitslab",
    }
    return {
        panel: _autosegment_arm(_json(runs / run / "autosegment.json"), fixed)
        for run, panel in runs_for.items()
        for fixed in [fixed_by_panel[panel]]
    }


def _autosegment_overall(
    arms: dict, pilot_seg: dict, panel_scores: dict[str, dict]
) -> str:
    """One AutoSegment comparison row per scored panel."""
    titles = {
        "pilot": "Pilot · BBBC039v1",
        "kromp": "Kromp · S-BSST265",
        "bbbc038": "BBBC038v1",
        "helacytonuc": "HeLaCytoNuc",
    }
    scored = {
        "pilot": pilot_seg,
        "kromp": panel_scores["kromp"],
        "bbbc038": panel_scores["bbbc038"],
        "helacytonuc": panel_scores["helacytonuc"],
    }
    rows = []
    for panel, scores in scored.items():
        best, _ = max(
            sorted(
                (
                    (key, value["chain_mean_f1"])
                    for key, value in scores.items()
                    if key != "autosegment"
                ),
            ),
            key=lambda item: item[1],
        )
        rows.append(
            (
                titles[panel],
                _number(arms[panel]["chain_mean_f1"]),
                MODELS[best][0],
                _number(scores[best]["chain_mean_f1"]),
                _number(scores["fixed"]["chain_mean_f1"]),
            )
        )
    return _table(
        "AutoSegment against the frozen decision models (same instance F1)",
        (
            "Panel",
            "AutoSegment nuclei F1 ↑",
            "Best decision-model arm",
            "Its chain F1 ↑",
            "Fixed recipe ↑",
        ),
        rows,
    )


FOUNDATION_ARMS = ("tabdpt", "realmlp", "tabm", "mitra")
FOUNDATION_ARMS_DIR = "coreweave-453"
FOUNDATION_RUNS = {
    "kromp": "kromp-foundation.json",
    "bbbc038": "bbbc038-foundation.json",
    "helacytonuc": "helacytonuc-foundation.json",
}
MITRA_DIR = "coreweave-483"
MITRA_RUNS = {
    "kromp": "kromp-mitra.json",
    "bbbc038": "bbbc038-mitra.json",
    "helacytonuc": "helacytonuc-mitra.json",
}


def _foundation_arms(runs: Path, panel: str) -> dict:
    payload = _json(runs / FOUNDATION_ARMS_DIR / FOUNDATION_RUNS[panel])
    arms = {
        arm: result
        for arm, result in payload["results"].items()
        if arm in FOUNDATION_ARMS
    }
    if "mitra" in FOUNDATION_ARMS:
        mitra = _json(runs / MITRA_DIR / MITRA_RUNS[panel])["results"]
        arms["mitra"] = mitra["mitra"]
    return arms


NIMBLE_RUNS = {
    "helacytonuc": {
        "nimble": "coreweave-521/nimble-metrics.json",
        "nimble2choice": f"{NIMBLE_V2}/helacytonuc-nimble2choice-metrics.json",
        "nimbleft": f"{NIMBLE_V2}/helacytonuc-nimbleft-metrics.json",
    },
    "kromp": {
        "nimble2choice": f"{NIMBLE_V2}/kromp-nimble2choice-metrics.json",
        "nimbleft": f"{NIMBLE_V2}/kromp-nimbleft-metrics.json",
    },
    "bbbc038": {
        "nimble2choice": f"{NIMBLE_V2}/bbbc038-nimble2choice-metrics.json",
        "nimbleft": f"{NIMBLE_V2}/bbbc038-nimbleft-metrics.json",
    },
}
NIMBLE_TRAINING_DIR = "coreweave-654"
SAME_SHARE = 1e-9  # accuracy and label share are the same number
NIMBLE_ANSWERS = {
    "shipped": f"{NIMBLE_V2}/answers-shipped-{{panel}}.json",
    "fine-tuned": f"{NIMBLE_V2}/answers-ft-{{panel}}.json",
}
PANEL_NAMES = {
    "helacytonuc": "HeLaCytoNuc",
    "kromp": "Kromp",
    "bbbc038": "BBBC038",
}


def _nimble_arms(runs: Path, panel: str, fixed: dict) -> dict:
    """Load one panel's Nimble arms, checked against that panel's fixed row."""
    arms = {}
    for arm, relative in NIMBLE_RUNS[panel].items():
        results = _json(runs / relative)["results"]
        if results["fixed"]["chain_mean_f1"] != fixed["chain_mean_f1"]:
            raise ValueError(
                f"{arm} was scored on different rows than the {panel} panel"
            )
        arms[arm] = results[arm]
    return arms


def _nimble_training(runs: Path) -> dict:
    """Read the fine-tune's saved selection and the label counts it saw."""
    folder = runs / NIMBLE_TRAINING_DIR
    chosen = _json(folder / "selection.json")["selected"]
    splits = _json(folder / "data/manifest.json")["splits"]
    validation = splits["validation"]
    return {
        "train_rows": splits["train"]["rows"],
        "validation_rows": validation["rows"],
        "learning_rate": chosen["lr"],
        "epoch": chosen["epoch"],
        "validation_accuracy": chosen["val_accuracy"],
        # ALGORITHMS lists components first, so label 0 is the components share.
        "components_share": validation["label_counts"][0] / validation["rows"],
        "focus": _nimble_focus_training(folder / "focus"),
    }


# The first Nimble runs (measurements named in the wrong order), by cohort:
# (shipped model's metrics, fine-tuned model's metrics).
NIMBLE_FIRST_RUNS = {
    "pilot": (
        "coreweave-569/pilot-nimble2choice-metrics.json",
        "coreweave-569/pilot-nimbleft-metrics.json",
    ),
    "aits": (
        "coreweave-569/aits-nimble2choice-metrics.json",
        "coreweave-569/aits-nimbleft-metrics.json",
    ),
    "kromp": (
        "coreweave-562/kromp-nimble2choice-metrics.json",
        "coreweave-563/kromp-nimbleft-metrics.json",
    ),
    "bbbc038": (
        "coreweave-562/bbbc038-nimble2choice-metrics.json",
        "coreweave-563/bbbc038-nimbleft-metrics.json",
    ),
    "helacytonuc": (
        "coreweave-522/nimble2choice-metrics.json",
        "coreweave-563/helacytonuc-nimbleft-metrics.json",
    ),
}


SAME = 1e-12  # scores this close count as equal


def _chain_f1(payload: dict, arm: str) -> float:
    """Chain F1 from either layout: a pilot receipt or a panel receipt."""
    score = payload["results"][arm]
    score = score.get(SEG, score)
    return float(score["chain_mean_f1"])


def _names_changed_nothing(runs: Path) -> bool:
    """Whether the corrected Nimble algorithm scores equal the first runs' scores."""
    for cohort, files in NIMBLE_FIRST_RUNS.items():
        for arm, first in zip(("nimble2choice", "nimbleft"), files, strict=True):
            again = _json(runs / NIMBLE_V2 / f"{cohort}-{arm}-metrics.json")
            if abs(_chain_f1(_json(runs / first), arm) - _chain_f1(again, arm)) > SAME:
                return False
    return True


def _nimble_focus_training(folder: Path) -> dict:
    """The focus adapter's saved selection and the rows it saw."""
    chosen = _json(folder / "ft/selection.json")["selected"]
    splits = _json(folder / "data/manifest.json")["splits"]
    return {
        "train_rows": splits["train"]["rows"],
        "validation_rows": splits["validation"]["rows"],
        "learning_rate": chosen["lr"],
        "epoch": chosen["epoch"],
        "validation_accuracy": chosen["val_accuracy"],
    }


def _focus_answers(runs: Path) -> str:
    """What Nimble said to the focus question, counted from its saved answers."""
    pilot = {
        arm: _json(runs / PILOT_FOCUS_FILES[arm])["answer_counts"][arm]
        for arm in PILOT_FOCUS_FILES
    }
    sweep = _json(runs / NIMBLE_V2 / "lsfm-focus.json")["answer_counts"]

    def said(counts: dict) -> str:
        return (
            f"{counts['in_focus']} in focus and {counts['out_of_focus']} out of focus"
        )

    names = {"nimble2choice": "The shipped model", "nimbleft": "The fine-tuned model"}
    return " ".join(
        f"{names[arm]} put {said(pilot[arm])} among the pilot test fields. "
        f"It put {said(sweep[arm])} among the light-sheet planes."
        for arm in PILOT_FOCUS_FILES
    )


def _nimble_answers(runs: Path) -> dict[str, dict[str, Counter]]:
    """Count the choices Nimble gave on each panel, straight from its answers."""
    counts: dict[str, dict[str, Counter]] = {}
    for model, pattern in NIMBLE_ANSWERS.items():
        counts[model] = {}
        for panel in PANEL_NAMES:
            requests = _json(runs / pattern.format(panel=panel))["requests"]
            counts[model][panel] = Counter(
                item["response"]["answers"]["decision"]["choice"].removeprefix("otsu-")
                for item in requests.values()
            )
    return counts


def _all_one_choice(counts: dict[str, Counter]) -> str | None:
    """Return the single choice given on every field of every panel, if any."""
    choices = {choice for counter in counts.values() for choice in counter}
    return choices.pop() if len(choices) == 1 else None


def _nimble_note(
    panels: dict,
    training: dict,
    answers: dict,
    focus: str = "",
    unchanged: bool | None = None,
) -> str:
    """Explain the Nimble rows using only their own saved numbers and answers."""
    shipped = {name: panels[name]["nimble2choice"] for name in PANEL_NAMES}
    four = panels["helacytonuc"]["nimble"]
    best = ", ".join(
        f"{shipped[name]['algorithm_top1']:.1%} of {PANEL_NAMES[name]}"
        for name in PANEL_NAMES
    )
    fixed = ", ".join(
        f"{panels[name]['fixed']['algorithm_top1']:.1%}" for name in PANEL_NAMES
    )
    text = (
        "<p><strong>Correction.</strong> Our first Nimble runs gave the model "
        "three measurement names in the wrong order. We called the focus score "
        "the blur local scale. We called the local focus score the correlation. "
        "We called the correlation the focus score. The error was in our prompt "
        "code, not in Nimble.</p>"
        "<p>We ran every Nimble row again with the right names, except the "
        "four-choice row. We also trained the fine-tuned adapters again. We "
        "cannot repeat the four-choice HeLaCytoNuc run, because we did not save "
        "its exact wording. It probably used the same wrong names.</p>"
        + (
            ""
            if unchanged is None
            else (
                "<p>The new algorithm scores equal the first scores to every "
                "digit on all five segmentation cohorts, for both models. Each "
                "model gives one answer on every field, so the scores cannot "
                "change. The focus scores are new.</p>"
                if unchanged
                else "<p>The new algorithm scores differ from the first scores. "
                "The table shows the new scores.</p>"
            )
        )
        + "<p>Nimble rows. The shipped model had no training and no worked "
        "examples. With the four-choice prompt, it picked the best-scoring "
        f"algorithm on {four['algorithm_top1']:.1%} of HeLaCytoNuc fields. With "
        f"the two-choice prompt, it did so on {best} fields. The fixed recipe "
        f"did so on {fixed} of those fields, in the same order. Every Nimble row "
        "takes its configuration from the fixed recipe. So any gap comes from the "
        "algorithm choice.</p>"
    )
    only = _all_one_choice(answers["shipped"])
    if only:
        total = sum(sum(c.values()) for c in answers["shipped"].values())
        text += (
            f"<p>The shipped model answered {only} on all {total} fields of the "
            "three panels, whatever the measurements were.</p>"
        )
    text += (
        "<p>The fine-tuned row starts from the same model. We fit a new adapter "
        "(a small set of added weights) on "
        f"{training['train_rows']} pilot training fields. This adapter chooses "
        f"the algorithm only. We chose learning rate {training['learning_rate']:g} "
        f"and epoch {training['epoch']} with {training['validation_rows']} pilot "
        "validation fields. We did not use the pilot test fields or the three "
        "panels to fit or to choose.</p>"
        "<p>A second adapter answers the focus question. We fit it on "
        f"{training['focus']['train_rows']} pilot training wells. We chose "
        f"learning rate {training['focus']['learning_rate']:g} and epoch "
        f"{training['focus']['epoch']} with "
        f"{training['focus']['validation_rows']} validation wells. The "
        f"validation accuracy was {training['focus']['validation_accuracy']:.1%}. "
        + focus
        + "</p>"
    )
    pairs = [panels[name]["nimbleft"]["paired_vs_fixed"] for name in PANEL_NAMES]
    if all(pair["gain"] == pair["loss"] == 0 for pair in pairs):
        total = sum(pair["tie"] for pair in pairs)
        text += (
            "<p>The fine-tuned model scored exactly the same as the fixed recipe "
            f"on all {total} fields of the three panels.</p>"
        )
    kept = _all_one_choice(answers["fine-tuned"])
    if kept:
        text += (
            f"<p>The fine-tuned model answered {kept} on every one of those fields. "
        )
        gap = abs(training["validation_accuracy"] - training["components_share"])
        if gap < SAME_SHARE:
            text += (
                f"Its validation accuracy ({training['validation_accuracy']:.1%}) "
                "equals the share of validation fields where components is best "
                f"({training['components_share']:.1%}). So it learned the common "
                "answer. It did not learn a rule that tells fields apart. "
            )
        text += "</p>"
    text += (
        "<p>The server kept the shipped attention backend. It ran with flashinfer "
        "autotuning and CUDA graphs off. We do not expect these settings to "
        "change the answers, but we did not test this. Each row is one run.</p>"
    )
    return text


def _pilot_arms(
    runs: Path, test_sha: str, pilot_fixed: dict, external_fixed: dict
) -> tuple[dict, dict]:
    """Load the later arms' pilot and Aitslab scores, checked against the fixed rows."""
    pilot: dict[str, dict] = {}
    external: dict[str, dict] = {}
    for names, pilot_file, external_file in PILOT_ARM_FILES:
        receipt = _json(runs / pilot_file)
        if receipt["test_table_sha256"] != test_sha:
            raise ValueError(f"{pilot_file} used a different pilot test table")
        results = _json(runs / external_file)["results"]
        if results["fixed"]["per_field"] != external_fixed["per_field"]:
            raise ValueError(f"{external_file} was scored on different Aitslab rows")
        for arm in names:
            rows = [
                row["image_id"] for row in receipt["results"][arm][SEG]["per_field"]
            ]
            if rows != [row["image_id"] for row in pilot_fixed["per_field"]]:
                raise ValueError(f"{arm} was scored on different pilot fields")
            pilot[arm] = receipt["results"][arm]
            if arm in PILOT_FOCUS_FILES:  # Nimble also answers the focus question
                focus = _json(runs / PILOT_FOCUS_FILES[arm])
                if focus["test_table_sha256"] != test_sha:
                    raise ValueError(f"{arm} focus used a different pilot test table")
                pilot[arm] = {**pilot[arm], QC: focus["results"][arm][QC]}
            external[arm] = results[arm]
    return pilot, external


def _later_arms_note(pilot: dict, external: dict, refit: dict) -> str:
    """Say how the later arms were added, using only their saved numbers."""
    text = (
        "<p>After the first release, we added TabDPT, RealMLP, TabM, Mitra-v2 "
        "and the two Nimble rows to the pilot and Aitslab results. They use the "
        "same pilot test fields, Aitslab fields and metrics as every other row. "
        "We fitted the tabular models on the pilot training rows only. Nimble "
        "chooses the algorithm and the focus. Its configuration comes from the "
        "fixed recipe.</p>"
    )
    same = {
        task: refit["tasks"][task]["same_choice_share"]
        for task in ("algorithm_selection", "parameter_configuration")
    }
    text += (
        "<p>We did not save the first Mitra-v2 fit, so we fitted it again for "
        f"these rows. On {refit['panel'].title()}, the new fit made the same "
        f"algorithm choice as the first fit on {same['algorithm_selection']:.0%} "
        "of the fields. It made the same configuration choice on "
        f"{same['parameter_configuration']:.0%}.</p>"
    )
    tabular = {
        arm: external[arm]["chain_mean_f1"] for arm in ("tabdpt", "realmlp", "tabm")
    }
    if len({round(value, 9) for value in tabular.values()}) == 1:
        count = external["tabdpt"]["n"]
        text += (
            f"<p>On Aitslab ({count} fields), TabDPT, RealMLP and TabM all "
            f"scored {next(iter(tabular.values())):.3f}. Their probabilities "
            "differ, but they made the same algorithm and configuration choices "
            "on every field.</p>"
        )
    return text


SAME_SCORE = 1e-9
FILL_RUNS = {
    "aitslab": "coreweave-612",
    "kromp": "coreweave-602",
    "bbbc038": "coreweave-614",
    "helacytonuc": "coreweave-604",
    "lsfm": "coreweave-615",
}
AITS_AUTOSEGMENT = "aits-autosegment"


def _fill_scores(
    runs: Path, panel: str, fixed: dict, only: tuple[str, ...] = ()
) -> dict:
    """Models scored later on a frozen panel, checked against its fixed rows."""
    payload = _json(runs / FILL_RUNS[panel] / "fill-metrics.json")
    if payload["results"]["fixed"]["per_field"] != fixed["per_field"]:
        raise ValueError(f"{panel}: the added models were scored on different rows")
    return {
        arm: score
        for arm, score in payload["results"].items()
        if arm != "fixed" and (not only or arm in only)
    }


def _fresh_panel_scores(runs: Path) -> dict[str, dict]:
    scores = {
        "kromp": _json(runs / "coreweave-kromp-chain/panel/metrics.json")["results"],
        "bbbc038": _json(runs / "coreweave-393/panel/metrics.json")["results"],
        "helacytonuc": _json(runs / "coreweave-401/panel/metrics.json")["results"],
    }
    for panel, extra in scores.items():
        frozen = _foundation_arms(runs, panel)
        if set(frozen) != set(FOUNDATION_ARMS):
            raise ValueError(f"foundation arms missing from the {panel} sidecar")
        scores[panel] = {**extra, **frozen}
    for panel, panel_scores in scores.items():
        panel_scores.update(_nimble_arms(runs, panel, panel_scores["fixed"]))
        added = _fill_scores(runs, panel, panel_scores["fixed"])
        if added.keys() & panel_scores.keys():
            raise ValueError(f"{panel}: an added model was already scored")
        panel_scores.update(added)
    return scores


def _fresh_panels(runs: Path, arms: dict, pilot_seg: dict, external: dict) -> dict:
    panel_scores = _fresh_panel_scores(runs)
    titles = {
        "kromp": "Kromp · S-BSST265",
        "bbbc038": "BBBC038v1",
        "helacytonuc": "HeLaCytoNuc",
    }
    chains = {}
    for name, scores in panel_scores.items():
        chains[f"{name}_chain"] = _fresh_chain_table(
            {**scores, "autosegment": arms[name]}, titles[name]
        )
    keyed = {
        "Pilot · BBBC039v1": (pilot_seg, "pilot"),
        "Kromp · S-BSST265": (
            {**panel_scores["kromp"], "autosegment": arms["kromp"]},
            "kromp",
        ),
        "BBBC038v1": (
            {**panel_scores["bbbc038"], "autosegment": arms["bbbc038"]},
            "bbbc038",
        ),
        "HeLaCytoNuc": (
            {**panel_scores["helacytonuc"], "autosegment": arms["helacytonuc"]},
            "helacytonuc",
        ),
        "Independent test · Aitslab-bioimaging1": (
            {**external, "autosegment": arms["aitslab"]},
            "aitslab",
        ),
    }
    rows = []
    for title, (scores, name) in keyed.items():
        best = max(
            (key for key in scores if key != "autosegment"),
            key=lambda key: scores[key]["chain_mean_f1"],
        )
        rows.append(
            (
                title,
                _number(arms[name]["chain_mean_f1"]),
                MODELS[best][0],
                _number(scores[best]["chain_mean_f1"]),
                _number(scores["fixed"]["chain_mean_f1"]),
            )
        )
    summary = _table(
        "AutoSegment against the frozen decision models (same instance F1)",
        (
            "Panel",
            "AutoSegment nuclei F1 ↑",
            "Best decision-model arm",
            "Its chain F1 ↑",
            "Fixed recipe ↑",
        ),
        rows,
    )
    return {
        "autosegment_overall": summary,
        "autosegment_table": _autosegment_table(runs),
        "lsfm_focus_table": _lsfm_table(runs),
        **chains,
        "nimble_note": _nimble_note(
            panel_scores,
            _nimble_training(runs),
            _nimble_answers(runs),
            _focus_answers(runs),
            _names_changed_nothing(runs),
        ),
        "kromp_fields": panel_scores["kromp"]["fixed"]["n"],
        "bbbc038_fields": panel_scores["bbbc038"]["fixed"]["n"],
        "helacytonuc_fields": panel_scores["helacytonuc"]["fixed"]["n"],
    }


def _snapshot(runs: Path, data: Path, archive: Path) -> dict:
    """Validate the saved evidence and collect public tables and image previews."""
    metrics, pilot_scores, files = _load_pilot(runs)
    pilot = {model: pilot_scores[model] for model in PILOT_MODELS}
    external = _json(runs / "aits-transfer-verified/metrics.json")["results"]
    expected_external = {model for model in PILOT_MODELS if model != "composed"}
    if external.keys() != expected_external:
        raise ValueError("external model set differs from the report")
    external = {model: external[model] for model in MODELS if model in external}
    external["composed"] = _fill_scores(
        runs, "aitslab", external["fixed"], only=("composed",)
    )["composed"]
    test_sha = metrics["split_audit"]["tables"]["test"]["sha256"]
    later_pilot, later_external = _pilot_arms(
        runs, test_sha, pilot["fixed"][SEG], external["fixed"]
    )
    pilot_all = {**pilot, **later_pilot}
    external_all = {
        model: {**external, **later_external}[model]
        for model in MODELS
        if model in {**external, **later_external}
    }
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
    pilot_seg = {model: score[SEG] for model, score in pilot_all.items()}
    footprints = _footprints(runs, metrics["selected_on_validation"])
    fresh_fixed = {
        "pilot": pilot_seg["fixed"],
        "kromp": _json(runs / "coreweave-kromp-chain/panel/metrics.json")["results"][
            "fixed"
        ],
        "bbbc038": _json(runs / "coreweave-393/panel/metrics.json")["results"]["fixed"],
        "helacytonuc": _json(runs / "coreweave-401/panel/metrics.json")["results"][
            "fixed"
        ],
    }
    fresh_fixed["aitslab"] = external["fixed"]
    arms = _autosegment_arms(runs, fresh_fixed)
    pilot_seg["autosegment"] = arms["pilot"]
    external_seg = {**external_all, "autosegment": arms["aitslab"]}
    three_task, chain_f1 = _summary_inputs(
        pilot_all, pilot_seg, external_seg, _fresh_panel_scores(runs), arms
    )
    three_task["autosegment"] = _autosegment_three_task(
        runs, arms["pilot"]["chain_mean_f1"]
    )
    return {
        "model_definitions": _model_definitions(),
        "summary_table": _summary_table(
            three_task,
            chain_f1,
            _lsfm_merged(runs)["models"],
            footprints,
        ),
        "footprint_note": _footprint_note(runs, footprints),
        "total_note": _total_note(three_task, footprints),
        "plot_data": _plot_json(
            _plot_data(
                pilot_all,
                three_task,
                footprints,
                {"autosegment": _json(runs / GATE_RUN)["pilot_test"]},
            )
        ),
        "safe_note": _safe_note(runs),
        "safe_table": _safe_table(runs),
        "safe_rescore_table": _safe_rescore_table(runs),
        "gaps_note": _gaps_note(runs),
        "overall_table": _overall_table(pilot_all),
        "later_arms_note": _later_arms_note(
            pilot_all, external_all, _json(runs / MITRA_REFIT_CHECK)
        ),
        "autosegment_overall": _autosegment_overall(
            arms, pilot_seg, _fresh_panel_scores(runs)
        ),
        "focus_table": _focus_table(
            pilot_all, {"autosegment": {QC: _json(runs / GATE_RUN)["pilot_test"]}}
        ),
        "algorithm_tables": _segmentation_tables(
            pilot_seg, external_all, "algorithm_selection"
        ),
        "configuration_tables": _segmentation_tables(
            pilot_seg, external_all, "parameter_configuration"
        ),
        "pilot_chain": _chain_table(pilot_seg, "Pilot · BBBC039v1"),
        "external_chain": _chain_table(
            external_seg, "Independent test · Aitslab-bioimaging1"
        ),
        "focus_examples": _focus_examples(
            data / "bbbc006", focus, {m: probabilities[m] for m in PILOT_MODELS}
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
        **_fresh_panels(runs, arms, pilot_seg, external_all),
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
