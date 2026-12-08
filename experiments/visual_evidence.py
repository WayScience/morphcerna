"""Build a portable image and decision snapshot from a frozen benchmark."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from skimage.segmentation import find_boundaries

from experiments.benchmark import _paths, _worker
from experiments.report import DISPLAY
from experiments.verify_comparison import _require_match
from morphcerna.datasets import BBBC039_SHA256, Field, bbbc006, bbbc039, sha256
from morphcerna.evaluation import qc_metrics
from morphcerna.experiment import QC_CLASSES, Record
from morphcerna.segmentation import GRID, instance_f1, segment

THUMBNAIL_EDGE = 480


def _thumbnail(
    pixels: NDArray, size: tuple[int, int], limits: tuple[float, float]
) -> Image.Image:
    low, high = limits
    gray = np.asarray(
        255 * np.clip((pixels - low) / max(high - low, 1), 0, 1), dtype=np.uint8
    )
    return Image.fromarray(gray).resize(size, Image.Resampling.LANCZOS)


def _size(pixels: NDArray) -> tuple[int, int]:
    height, width = pixels.shape
    scale = min(1, THUMBNAIL_EDGE / max(height, width))
    return round(width * scale), round(height * scale)


def _limits(pixels: NDArray) -> tuple[float, float]:
    low, high = np.quantile(pixels, [0.01, 0.99])
    return float(low), float(high)


def _outline(labels: NDArray, size: tuple[int, int], path: Path) -> None:
    # BOX resizing keeps thin native-resolution boundaries visible in the preview.
    edge = find_boundaries(labels, mode="inner")
    image = Image.fromarray(np.uint8(edge) * 255).resize(size, Image.Resampling.BOX)
    alpha = image.point(lambda value: min(255, value * 2))
    color = (77, 232, 167) if path.stem.endswith("reference") else (255, 166, 92)
    layer = Image.new("RGB", size, color)
    layer.putalpha(alpha)
    layer.save(path, optimize=True)


def _segmentation_choice(
    pixels: NDArray, reference: NDArray, choice: dict, size: tuple[int, int], path: Path
) -> dict:
    algorithm = choice["algorithm"]
    parameters = GRID[algorithm][choice["configuration_index"]]
    mask = segment(pixels, algorithm, parameters)
    if not np.isclose(
        instance_f1(reference, mask), choice["instance_f1"], atol=1e-12, rtol=0
    ):
        raise ValueError("rendered mask does not match frozen instance F1")
    _outline(mask, size, path)
    return {**choice, "parameters": parameters, "outline": f"assets/{path.name}"}


def _focus_choices(ids: list[str], scores: NDArray) -> dict[str, dict]:
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate focus image IDs")
    if (
        scores.shape != (len(ids), len(QC_CLASSES))
        or not np.isfinite(scores).all()
        or np.any((scores < 0) | (scores > 1))
        or not np.allclose(scores.sum(axis=1), 1)
    ):
        raise ValueError("invalid focus probability matrix")
    return {
        key: {"choice": QC_CLASSES[int(row.argmax())], "confidence": float(row.max())}
        for key, row in zip(ids, scores, strict=True)
    }


def _read_focus_scores(run: Path, model: str, temp: Path) -> NDArray:
    if (run / "predictions").is_dir():
        path = run / "predictions" / f"{model}-test.npz"
    elif model == "kev3":
        path = run / "kev-test.npz"
    else:
        path = temp / f"{model}.npz"
        _worker("score-family", run, model, "--partition", "test", "--out", str(path))
    with np.load(path, allow_pickle=False) as result:
        return result["image_qc"]


def _focus_predictions(run: Path, metrics: dict, records: list[Record]) -> dict:
    ids = [r["image_id"] for r in records]
    labels = np.array([QC_CLASSES.index(r["qc_label"] or "") for r in records])
    conditions = [r["condition"] for r in records]
    output = {}
    with TemporaryDirectory() as temporary:
        for model, results in metrics["test"].items():
            scores = _read_focus_scores(run, model, Path(temporary))
            output[model] = _focus_choices(ids, scores)
            expected = results["BBBC006v1"]
            _require_match(
                qc_metrics(labels, scores), expected["overall"], f"{model}.focus"
            )
            for condition, values in expected["by_condition"].items():
                keep = np.array([name == condition for name in conditions])
                measured = qc_metrics(labels[keep], scores[keep])
                _require_match(
                    measured,
                    {key: values[key] for key in measured},
                    f"{model}.{condition}",
                )
    output["composed"] = output[metrics["selected_on_validation"]["image_qc"]]
    return output


def _segmentation_rows(metrics: dict, ids: set[str]) -> dict:
    models = {**metrics["test"], "composed": metrics["composed_test"]}
    result = {}
    for model, scores in models.items():
        rows = scores["BBBC039v1"]["per_field"]
        by_id = {row["image_id"]: row for row in rows}
        if len(by_id) != len(rows) or set(by_id) != ids:
            raise ValueError(
                f"segmentation sample set does not match frozen run: {model}"
            )
        result[model] = by_id
    return result


def _segmentation_field(field: Field, rows: dict, assets: Path, index: int) -> dict:
    if field.mask is None:
        raise ValueError(f"missing reference mask: {field.image_id}")
    key = f"s{index:02d}"
    size = _size(field.pixels)
    _thumbnail(field.pixels, size, _limits(field.pixels)).save(assets / f"{key}.png")
    _outline(field.mask, size, assets / f"{key}-reference.png")
    choices, rendered = {}, {}
    for model, examples in rows.items():
        choice = examples[field.image_id]
        if choice["group"] != field.group:
            raise ValueError(f"segmentation plate does not match: {field.image_id}")
        candidate = (choice["algorithm"], choice["configuration_index"])
        if candidate not in rendered:
            path = assets / f"{key}-{len(rendered)}.png"
            rendered[candidate] = _segmentation_choice(
                field.pixels, field.mask, choice, size, path
            )
        checked = rendered[candidate]
        if checked["instance_f1"] != choice["instance_f1"]:
            raise ValueError(f"inconsistent scores for one mask: {field.image_id}")
        choices[model] = {
            **{
                name: choice[name]
                for name in (
                    "algorithm",
                    "instance_f1",
                    "algorithm_confidence",
                    "parameter_confidence",
                )
            },
            "parameters": checked["parameters"],
            "outline": checked["outline"],
        }
    return {
        "id": field.image_id,
        "plate": field.group,
        "size": size,
        "image": f"assets/{key}.png",
        "reference": f"assets/{key}-reference.png",
        "oracle_f1": rows["composed"][field.image_id]["oracle_f1"],
        "choices": choices,
    }


def _focus_fields(
    root: Path, records: list[Record], choices: dict, assets: Path
) -> list[dict]:
    panel = json.loads((root / "panel.json").read_text())
    manifest = {r["image_id"]: r for r in panel if r["split"] == "test"}
    expected = {r["image_id"]: r for r in records}
    wells: dict[str, list[Field]] = defaultdict(list)
    fields = list(bbbc006(root, "test"))
    if len(fields) != len(expected) or {f.image_id for f in fields} != set(expected):
        raise ValueError("focus sample set does not match frozen run")
    for field in fields:
        record = expected[field.image_id]
        if (field.group, field.qc_label, field.condition) != (
            record["group"],
            record["qc_label"],
            record["condition"],
        ):
            raise ValueError(f"focus metadata does not match: {field.image_id}")
        wells[field.group].append(field)
    results = []
    for well, planes in sorted(wells.items()):
        # One intensity window per well, computed across the displayed planes.
        limits = _limits(np.stack([f.pixels for f in planes]))
        for field in sorted(planes, key=lambda f: manifest[f.image_id]["plane"]):
            raw = manifest[field.image_id]
            key = f"q{len(results):02d}"
            size = _size(field.pixels)
            _thumbnail(field.pixels, size, limits).save(assets / f"{key}.png")
            results.append(
                {
                    "id": field.image_id,
                    "well": well,
                    "plane": raw["plane"],
                    "reference": field.qc_label,
                    "condition": field.condition,
                    "size": size,
                    "image": f"assets/{key}.png",
                    "source_sha256": raw["sha256"],
                    "choices": {
                        model: by_id[field.image_id] for model, by_id in choices.items()
                    },
                }
            )
    return results


def build_snapshot(run: Path, data: Path, output: Path) -> None:
    """Extract only test previews and joined decisions, not raw data or weights."""
    metrics_path = run / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    test_hash = metrics["split_audit"]["tables"]["test"]["sha256"]
    if sha256(run / "test.jsonl") != test_hash:
        raise ValueError("test table checksum does not match frozen benchmark")
    records = _paths(run, "test")
    focus = [row for row in records if row["dataset"] == "BBBC006v1"]
    seg = {row["image_id"] for row in records if row["dataset"] == "BBBC039v1"}
    seg_root = data / "bbbc039"
    for name, digest in BBBC039_SHA256.items():
        if sha256(seg_root / name) != digest:
            raise ValueError(f"BBBC039 checksum mismatch: {name}")
    seg_rows = _segmentation_rows(metrics, seg)
    focus_choices = _focus_predictions(run, metrics, focus)
    assets = output / "assets"
    output.mkdir(parents=True)
    assets.mkdir()
    segmentation = [
        _segmentation_field(field, seg_rows, assets, index)
        for index, field in enumerate(bbbc039(seg_root, "test"))
    ]
    if len(segmentation) != len(seg) or {row["id"] for row in segmentation} != seg:
        raise ValueError("BBBC039 archive does not match frozen test fields")
    focus_rows = _focus_fields(data / "bbbc006", focus, focus_choices, assets)
    model_metrics = {**metrics["test"], "composed": metrics["composed_test"]}
    summaries = {
        model: {
            "focus_f1": m["BBBC006v1"]["overall"]["macro_f1"],
            "segmentation_f1": m["BBBC039v1"]["chain_mean_f1"],
            "paired_delta": m["BBBC039v1"]["paired_delta_vs_fixed"],
            "paired_interval": m["BBBC039v1"]["paired_delta_ci95_grouped"],
        }
        for model, m in model_metrics.items()
    }
    receipt = {
        "schema": 1,
        "metrics_sha256": sha256(metrics_path),
        "test_sha256": test_hash,
        "segmentation_archive_sha256": BBBC039_SHA256,
        "selected": metrics["selected_on_validation"],
        "models": {model: DISPLAY[model] for model in summaries},
        "summary": summaries,
        "segmentation": segmentation,
        "focus": focus_rows,
        "assets": {f"assets/{p.name}": sha256(p) for p in sorted(assets.iterdir())},
    }
    (output / "snapshot.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    )


def main() -> None:
    """Export a versioned visual snapshot for the static report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    build_snapshot(options.run, options.data, options.output)


if __name__ == "__main__":
    main()
