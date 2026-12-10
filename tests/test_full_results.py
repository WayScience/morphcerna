"""Check that comparison examples use aligned, distinctly colored boundaries."""

import base64
import gzip
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from experiments.build_site import build as build_site
from experiments.full_results import (
    MODELS,
    _outline_image,
    _pilot_components,
    _rebuild_mask,
)


def test_outline_keeps_the_same_boundary_when_only_model_color_changes() -> None:
    background = 45
    gray = Image.new("L", (8, 8), background)
    mask = np.zeros((8, 8), dtype=int)
    mask[2:6, 2:6] = 1
    colors = [model[1] for model in MODELS.values()]
    assert len(colors) == len(set(colors))
    changes = []
    for color in colors:
        encoded = _outline_image(gray, mask, color)
        assert encoded.startswith("data:image/png;base64,")
        with Image.open(io.BytesIO(base64.b64decode(encoded.split(",", 1)[1]))) as png:
            values = np.asarray(png)
        changes.append(np.any(values != background, axis=2))
        assert np.any(np.all(values == tuple(bytes.fromhex(color[1:])), axis=2))
    assert changes[0].any()
    for same in changes[1:]:
        np.testing.assert_array_equal(same, changes[0])


def test_rebuilt_mask_refuses_a_stale_field_score() -> None:
    values = np.zeros((10, 10), dtype=np.uint8)
    row = {"algorithm": "otsu_components", "configuration_index": 0, "instance_f1": 0.0}
    with pytest.raises(ValueError, match="does not match the saved score"):
        _rebuild_mask(values, values, row)


def test_overall_score_weights_three_task_utilities_not_the_segmentation_chain() -> (
    None
):
    receipt = {
        "BBBC006v1": {"overall": {"macro_f1": 0.3}},
        "BBBC039v1": {
            "mean_oracle_f1": 0.9,
            "algorithm_regret": 0.1,
            "parameter_mean_f1": 0.7,
            "chain_mean_f1": 0.5,
        },
    }
    assert _pilot_components(receipt) == pytest.approx((0.3, 0.8, 0.7, 0.6))


def test_pages_build_only_publishes_report_at_the_root(tmp_path: Path) -> None:
    template = tmp_path / "report.html"
    template.write_text("<!doctype html><title>Report</title><p>$report</p>")
    snapshot = tmp_path / "report.json.gz"
    snapshot.write_bytes(gzip.compress(json.dumps({"report": "Verified"}).encode()))
    output = tmp_path / "pages"
    build_site(output, snapshot=snapshot, template=template)
    assert {path.name for path in output.iterdir()} == {"index.html", ".nojekyll"}
    assert (output / "index.html").read_text().endswith("<p>Verified</p>")
