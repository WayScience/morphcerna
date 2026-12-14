"""Check that comparison examples use aligned, distinctly colored boundaries."""

import base64
import gzip
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from experiments.build_site import build as build_site
from experiments.full_results import (
    MODEL_LINKS,
    MODELS,
    PANEL_NAMES,
    PILOT_ARM_FILES,
    PILOT_ARMS,
    _later_arms_note,
    _model_definitions,
    _nimble_arms,
    _nimble_note,
    _outline_image,
    _overall_table,
    _pilot_arms,
    _pilot_components,
    _rebuild_mask,
    _summary_inputs,
    _summary_table,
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


def _panels(tied: bool = True) -> dict:
    pair = (
        {"gain": 0, "tie": 10, "loss": 0} if tied else {"gain": 1, "tie": 8, "loss": 1}
    )
    return {
        name: {
            "fixed": {"algorithm_top1": 0.9},
            "nimble": {"algorithm_top1": 0.5},
            "nimble2choice": {"algorithm_top1": 0.25},
            "nimbleft": {"paired_vs_fixed": pair},
        }
        for name in PANEL_NAMES
    }


def _training(accuracy: float = 0.8) -> dict:
    return {
        "train_rows": 120,
        "validation_rows": 48,
        "learning_rate": 5e-5,
        "epoch": 1,
        "validation_accuracy": accuracy,
        "components_share": 0.8,
    }


def _answers(shipped: str = "watershed", tuned: str = "components") -> dict:
    return {
        "shipped": {name: Counter({shipped: 10}) for name in PANEL_NAMES},
        "fine-tuned": {name: Counter({tuned: 10}) for name in PANEL_NAMES},
    }


def test_nimble_note_reads_its_numbers_from_the_data() -> None:
    note = _nimble_note(_panels(), _training(), _answers())
    assert "50.0% of HeLaCytoNuc fields with the four-choice" in note
    assert "25.0% of HeLaCytoNuc, 25.0% of Kromp, 25.0% of BBBC038" in note
    assert "90.0%, 90.0%, 90.0%" in note
    assert "answered watershed on all 30 fields" in note
    assert "on 120 pilot training fields" in note
    assert "exactly the same as the fixed recipe on all 30 fields" in note
    assert "It answered components on every one of those fields." in note
    assert "learned the common answer" in note


def test_nimble_note_makes_no_claim_the_data_does_not_support() -> None:
    mixed = {
        "shipped": {
            name: Counter({"watershed": 5, "components": 5}) for name in PANEL_NAMES
        },
        "fine-tuned": {
            name: Counter({"components": 5, "watershed": 5}) for name in PANEL_NAMES
        },
    }
    note = _nimble_note(_panels(tied=False), _training(accuracy=0.9), mixed)
    assert "answered watershed on all" not in note
    assert "exactly the same as the fixed recipe" not in note
    assert "on every one of those fields" not in note
    assert "learned the common answer" not in note


def test_nimble_arms_refuse_rows_scored_against_a_different_fixed_recipe(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "coreweave-562"
    folder.mkdir()
    results = {"fixed": {"chain_mean_f1": 0.5}, "nimble2choice": {}}
    (folder / "kromp-nimble2choice-metrics.json").write_text(
        json.dumps({"results": results})
    )
    with pytest.raises(ValueError, match="different rows"):
        _nimble_arms(tmp_path, "kromp", {"chain_mean_f1": 0.6})


def test_every_model_links_to_its_code_or_paper() -> None:
    assert set(MODEL_LINKS) == set(MODELS)
    for model, links in MODEL_LINKS.items():
        assert links, model
        urls = [url for _, url in links]
        assert len(set(urls)) == len(urls), model
        assert all(url.startswith("https://") for url in urls), model


def test_definitions_render_each_link_as_an_anchor() -> None:
    html = _model_definitions()
    for links in MODEL_LINKS.values():
        for label, url in links:
            assert f'<a href="{url}">{label}</a>' in html
    assert html.count("Learn more:") == len(MODELS)


def _pilot_score(focus: float | None, chain: float) -> dict:
    score = {
        "BBBC039v1": {
            "mean_oracle_f1": 0.9,
            "algorithm_regret": 0.1,
            "parameter_mean_f1": 0.7,
            "chain_mean_f1": chain,
        }
    }
    if focus is not None:
        score["BBBC006v1"] = {"overall": {"macro_f1": focus}}
    return score


def test_a_model_without_a_focus_step_has_no_three_task_score() -> None:
    focus, algorithm, configuration, overall = _pilot_components(
        _pilot_score(None, 0.5)
    )
    assert (focus, overall) == (None, None)
    assert (algorithm, configuration) == pytest.approx((0.8, 0.7))


def test_overall_table_lists_models_without_a_focus_score_last() -> None:
    table = _overall_table(
        {
            "nimble2choice": _pilot_score(None, 0.5),
            "fixed": _pilot_score(0.2, 0.5),
            "tabdpt": _pilot_score(0.9, 0.5),
        }
    )
    labels = [MODELS[name][0] for name in ("tabdpt", "fixed", "nimble2choice")]
    assert sorted(labels, key=table.index) == labels
    assert "no focus step" in table
    assert "<td>—</td>" in table


def _arm_files(tmp_path: Path, sha: str, fixed_rows: list[dict]) -> Path:
    runs = tmp_path / "runs"
    for names, pilot_file, external_file in PILOT_ARM_FILES:
        (runs / pilot_file).parent.mkdir(parents=True, exist_ok=True)
        pilot_rows = [{"image_id": f"f{i}"} for i in range(2)]
        (runs / pilot_file).write_text(
            json.dumps(
                {
                    "test_table_sha256": sha,
                    "results": {
                        name: {"BBBC039v1": {"per_field": pilot_rows}} for name in names
                    },
                }
            )
        )
        (runs / external_file).write_text(
            json.dumps(
                {
                    "results": {
                        "fixed": {"per_field": fixed_rows},
                        **{name: {"chain_mean_f1": 0.5} for name in names},
                    }
                }
            )
        )
    return runs


def test_later_arms_load_only_when_scored_on_the_same_rows(tmp_path: Path) -> None:
    rows = [{"image_id": "a", "instance_f1": 0.5}]
    runs = _arm_files(tmp_path, "sha", rows)
    fixed = {"per_field": [{"image_id": "f0"}, {"image_id": "f1"}]}
    pilot, external = _pilot_arms(runs, "sha", fixed, {"per_field": rows})
    assert set(pilot) == set(PILOT_ARMS) == set(external)
    with pytest.raises(ValueError, match="different pilot test table"):
        _pilot_arms(runs, "other", fixed, {"per_field": rows})
    with pytest.raises(ValueError, match="different Aitslab rows"):
        _pilot_arms(runs, "sha", fixed, {"per_field": [{"image_id": "b"}]})
    with pytest.raises(ValueError, match="different pilot fields"):
        _pilot_arms(
            runs, "sha", {"per_field": [{"image_id": "z"}]}, {"per_field": rows}
        )


def test_later_arms_note_reads_the_refit_check_and_ties_from_the_data() -> None:
    refit = {
        "panel": "kromp",
        "tasks": {
            "algorithm_selection": {"same_choice_share": 1.0},
            "parameter_configuration": {"same_choice_share": 0.75},
        },
    }
    arm = {"chain_mean_f1": 0.792, "n": 10}
    note = _later_arms_note({}, {"tabdpt": arm, "realmlp": arm, "tabm": arm}, refit)
    assert "Kromp" in note and "100%" in note and "75%" in note
    assert "all scored 0.792" in note
    different = {**arm, "chain_mean_f1": 0.7}
    note = _later_arms_note(
        {}, {"tabdpt": arm, "realmlp": different, "tabm": arm}, refit
    )
    assert "all scored" not in note


def test_summary_table_puts_each_model_on_one_row_with_dashes_for_missing_cohorts() -> (
    None
):
    chain = {
        "pilot": {"fixed": 0.8, "tabdpt": 0.81, "nimble2choice": 0.7},
        "aitslab": {"fixed": 0.83, "tabdpt": 0.79},
        "kromp": {"fixed": 0.65, "tabdpt": 0.64},
        "bbbc038": {"fixed": 0.64},
        "helacytonuc": {"fixed": 0.88, "tabdpt": 0.89},
    }
    table = _summary_table(
        {"fixed": 0.71, "tabdpt": 0.77},
        chain,
        {"fixed": {"macro_f1": 0.41}},
    )
    body = table.split("<tbody>")[1]
    assert body.count("<tr>") == len(chain["pilot"])
    labels = [MODELS[name][0] for name in ("fixed", "tabdpt", "nimble2choice")]
    assert sorted(labels, key=table.index) == labels  # most cohorts first
    nimble = body.split(MODELS["nimble2choice"][0])[1].split("</tr>")[0]
    assert nimble.count("<td>—</td>") == len(chain) + 1  # all but pilot chain
    assert "<td>1</td>" in nimble


def test_summary_inputs_add_autosegment_to_each_panel() -> None:
    pilot = {"fixed": _pilot_score(0.2, 0.5)}
    seg = {"fixed": {"chain_mean_f1": 0.5}}
    external = {"fixed": {"chain_mean_f1": 0.6}}
    panels = {name: {"fixed": {"chain_mean_f1": 0.7}} for name in ("kromp", "bbbc038")}
    arms = {name: {"chain_mean_f1": 0.1} for name in panels}
    three_task, chain = _summary_inputs(pilot, seg, external, panels, arms)
    assert three_task["fixed"] == pytest.approx((0.2 + 0.8 + 0.7) / 3)
    assert chain["aitslab"] == {"fixed": 0.6}
    assert chain["kromp"]["autosegment"] == arms["kromp"]["chain_mean_f1"]
    assert "autosegment" not in chain["pilot"]
