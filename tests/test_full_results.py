"""Check that comparison examples use aligned, distinctly colored boundaries."""

import base64
import gzip
import io
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from experiments.build_site import build as build_site
from experiments.full_results import (
    FOOTPRINT_PEAKS,
    FOOTPRINT_SIZES,
    HF_FOLDERS,
    HF_REPO,
    MODEL_LINKS,
    MODELS,
    NIMBLE_V2,
    NO_NUMBER,
    PANEL_NAMES,
    PILOT_ARM_FILES,
    PILOT_ARMS,
    PILOT_FOCUS_FILES,
    PLOT_COLORS,
    PLOT_TASKS,
    SAFE_EXPORT,
    SAFE_FAMILIES,
    SAFE_PEAKS,
    SAFE_SIZES,
    SAFE_VERIFY,
    SUMMARY_CHAIN_COHORTS,
    TASKS,
    TOTAL_WEIGHTS,
    Caveat,
    Reason,
    _cost_credit,
    _footprint_cells,
    _footprints,
    _later_arms_note,
    _model_definitions,
    _nimble_arms,
    _nimble_note,
    _number,
    _outline_image,
    _overall_table,
    _pilot_arms,
    _pilot_components,
    _plot_data,
    _plot_json,
    _rebuild_mask,
    _safe_note,
    _safe_rescore_table,
    _safe_table,
    _size_text,
    _summary_cell,
    _summary_inputs,
    _summary_table,
    _total_cell,
    _total_note,
    _total_scores,
    _value_of,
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
        "focus": {
            "train_rows": 56,
            "validation_rows": 16,
            "learning_rate": 5e-5,
            "epoch": 3,
            "validation_accuracy": 1.0,
        },
    }


def _answers(shipped: str = "watershed", tuned: str = "components") -> dict:
    return {
        "shipped": {name: Counter({shipped: 10}) for name in PANEL_NAMES},
        "fine-tuned": {name: Counter({tuned: 10}) for name in PANEL_NAMES},
    }


def test_nimble_note_reads_its_numbers_from_the_data() -> None:
    note = _nimble_note(_panels(), _training(), _answers(), "It said X.")
    assert "Correction." in note
    assert "56 pilot training wells" in note
    assert "The validation accuracy was 100.0%" in note
    assert "It said X." in note
    assert "equal the first scores" not in note  # not claimed unless checked
    changed = _nimble_note(_panels(), _training(), _answers(), "", unchanged=False)
    assert "differ from the first scores" in changed
    same = _nimble_note(_panels(), _training(), _answers(), "", unchanged=True)
    assert "equal the first scores to every digit" in same
    assert "50.0% of HeLaCytoNuc fields. With the two" in note
    assert "25.0% of HeLaCytoNuc, 25.0% of Kromp, 25.0% of BBBC038" in note
    assert "90.0%, 90.0%, 90.0%" in note
    assert "answered watershed on all 30 fields" in note
    assert "on 120 pilot training fields" in note
    assert "exactly the same as the fixed recipe on all 30 fields" in note
    assert "answered components on every one of those fields." in note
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
    folder = tmp_path / NIMBLE_V2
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
        for path in (pilot_file, external_file):
            (runs / path).parent.mkdir(parents=True, exist_ok=True)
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
        for arm, focus_file in PILOT_FOCUS_FILES.items():
            if arm in names:
                (runs / focus_file).parent.mkdir(parents=True, exist_ok=True)
                (runs / focus_file).write_text(
                    json.dumps(
                        {
                            "test_table_sha256": sha,
                            "results": {arm: {"BBBC006v1": {"overall": {}}}},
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
    # Nimble's focus answers are folded into its pilot score; the others have their own.
    assert all("BBBC006v1" in pilot[arm] for arm in PILOT_FOCUS_FILES)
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


NOT_RUN_CELLS = 6  # the three-task score, four cohorts and the light sheet


def _complete_chain(models: tuple[str, ...]) -> dict:
    cohorts = ("pilot", "aitslab", "kromp", "bbbc038", "helacytonuc")
    return {
        cohort: {model: 0.5 + 0.01 * i for i, model in enumerate(models)}
        for cohort in cohorts
    }


def test_summary_table_puts_each_model_on_one_row_and_says_why_a_cell_is_empty() -> (
    None
):
    models = ("fixed", "tabdpt", "nimble")
    chain = _complete_chain(models)
    for cohort in ("pilot", "aitslab", "kromp", "bbbc038"):
        del chain[cohort]["nimble"]  # the four-choice prompt ran on one cohort only
    footprints = {
        model: {"storage": 6_000, "memory": (156_000_000, "RAM")} for model in models
    }
    table = _summary_table(
        {"fixed": 0.71, "tabdpt": 0.77},
        chain,
        {"fixed": {"macro_f1": 0.41}, "tabdpt": {"macro_f1": 0.45}},
        footprints,
    )
    body = table.split("<tbody>")[1]
    assert body.count("<tr>") == len(models)
    nimble = body.split(MODELS["nimble"][0])[1].split("</tr>")[0]
    # Six cells have no number, and neither has its total; each says "not run"
    # and carries its reason.
    assert nimble.count('class="reason"') == NOT_RUN_CELLS + 1
    assert nimble.count(">not run</td>") == NOT_RUN_CELLS + 1
    assert "wording was not saved" in nimble
    assert "<td>—</td>" not in body
    fixed = body.split(MODELS["fixed"][0])[1].split("</tr>")[0]
    assert '<td data-value="6000.0">6 KB</td>' in fixed
    assert '<td data-value="156000000.0">156 MB RAM</td>' in fixed
    assert "<td>6</td>" in fixed  # all six cohorts scored
    # Both scored models have the same size, so each gets the full credit.
    assert "<td>0.855</td>" in fixed
    assert "<td>1</td>" in nimble  # HeLaCytoNuc only


def test_a_score_with_a_warning_keeps_its_number_and_shows_the_warning() -> None:
    chain = _complete_chain(("fixed", "autosegment"))
    caveat = Caveat(0.664, "Two parts, not three.")
    table = _summary_table(
        {"fixed": 0.71, "autosegment": caveat},
        chain,
        {"fixed": {"macro_f1": 0.41}, "autosegment": {"macro_f1": 0.41}},
        {},
    )
    cell = (
        '<td class="caveat" data-value="0.664" title="Two parts, not three.">0.664</td>'
    )
    assert cell in table
    assert _value_of(caveat) == 0.664  # noqa: PLR2004
    assert table.index("Fixed recipe") < table.index("CP Anywhere AutoSegment")


def test_a_gap_without_a_stated_reason_stops_the_build() -> None:
    chain = _complete_chain(("fixed", "tabdpt"))
    del chain["kromp"]["tabdpt"]
    with pytest.raises(ValueError, match="tabdpt has no kromp score"):
        _summary_table(
            {"fixed": 0.7, "tabdpt": 0.7},
            chain,
            {"fixed": {"macro_f1": 0.4}, "tabdpt": {"macro_f1": 0.4}},
            {},
        )


def test_every_stated_reason_names_a_real_model_and_column() -> None:
    columns = {
        "three_task",
        "light_sheet",
        *(name for name, _ in SUMMARY_CHAIN_COHORTS),
    }
    assert set(NO_NUMBER) <= set(MODELS)
    for model, cells in NO_NUMBER.items():
        assert set(cells) <= columns, model
        for text, why in cells.values():
            assert text in {"n/a", "not run"}
            assert why.endswith(".")


def test_the_unrepeatable_four_choice_prompt_is_not_hidden() -> None:
    cell = _summary_cell("nimble", "kromp", None)
    assert isinstance(cell, Reason)
    assert cell.text == "not run"
    assert "wording was not saved" in cell.why
    assert _summary_cell("nimble", "kromp", 0.5) == "0.500"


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


def test_sizes_read_in_the_unit_that_keeps_two_or_three_digits() -> None:
    assert _size_text(6_472) == "6 KB"
    assert _size_text(302_735_005) == "303 MB"
    assert _size_text(1_804_834_572) == "1.8 GB"


def test_a_model_without_a_measurement_shows_dashes() -> None:
    assert _footprint_cells(None) == ("—", "—")
    storage, memory = _footprint_cells(
        {"storage": 2_000_000, "memory": (5_000_000_000, "GPU")}
    )
    assert storage == ("2 MB", 2_000_000.0)
    assert memory == ("5.0 GB GPU", 5_000_000_000.0)


def _write(path: Path, content: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content if isinstance(content, str) else json.dumps(content))


SAFE_PANELS = ("kromp", "bbbc038", "helacytonuc", "lsfm")


def _write_safe(runs: Path, **changes: float) -> None:
    """Receipts for the pickle-free files: three models, four panels."""
    _write(
        runs / SAFE_SIZES,
        {"realmlp": {"bytes": 2}, "tabm": {"bytes": 3}, "tabdpt": {"bytes": 7}},
    )
    peaks = [
        {"family": family, "task": task, "peak_rss_bytes": base + index}
        for family, base in (("realmlp", 40), ("tabm", 70), ("tabdpt", 600))
        for index, task in enumerate(TASKS)
    ]
    _write(runs / SAFE_PEAKS, "\n".join(json.dumps(row) for row in peaks) + "\n")
    export = [
        {
            "family": family,
            "task": task,
            "safetensors_bytes": 1,
        }
        for family in SAFE_FAMILIES
        for task in TASKS
    ]
    _write(runs / SAFE_EXPORT, export)
    compared = {
        "algorithm_selection": {
            "rows": 5,
            "max_abs_difference": changes.get("difference", 1e-7),
            "argmax_flips": changes.get("flips", 0),
        }
    }
    panels = {}
    for panel in SAFE_PANELS:
        key = "macro_f1" if panel == "lsfm" else "chain_f1"
        panels[panel] = {
            family: {
                "compared_with_pickle": compared,
                key: 0.5 + changes.get("score_gap", 0.0),
                f"{key}_from_pickle": 0.5,
            }
            for family in SAFE_FAMILIES
        }
    verify = {
        "pickle_library_imported": changes.get("imported", False),
        "panels": panels,
    }
    _write(runs / SAFE_VERIFY, verify)


def _footprint_runs(tmp_path: Path) -> Path:
    runs = tmp_path / "runs"
    sizes = {
        name: {"bytes": size, "files": {}}
        for name, size in {
            "fixed": 10,
            "lightgbm": 200,
            "catboost": 30,
            "tabpfn": 4,
            "kev3": 5,
            "heads-only": 5,
            "kev-pointer": 6,
            "residual": 7,
            "tabular-linear": 7,
            "autosegment": 8,
            "nimble": 90,
            "nimble2choice": 90,
            "nimbleft": 91,
            "tabdpt": 11,
            "realmlp": 12,
            "tabm": 13,
            "mitra": 14,
            "tabicl-pretrained": 15,
            "tabicl-validation-selected": 16,
        }.items()
    }
    _write(runs / FOOTPRINT_SIZES, sizes)
    _write_safe(runs)
    peaks = [
        {"family": family, "task": task, "peak_rss_bytes": base + index}
        for family, base in (
            ("tabdpt", 1000),
            ("realmlp", 900),
            ("tabm", 800),
            ("tabicl-pretrained", 700),
            ("tabicl-finetuned", 750),
        )
        for index, task in enumerate(TASKS)
    ]
    peaks.append({"family": "kev-pointer", "task": "all", "peak_rss_bytes": 5000})
    tabular, pointer = peaks[:-1], peaks[-1:]
    _write(
        runs / FOOTPRINT_PEAKS[0],
        "\n".join(json.dumps(row) for row in tabular) + "\n",
    )
    _write(runs / FOOTPRINT_PEAKS[2], json.dumps(pointer[0]) + "\n")
    mitra = [
        {"family": "mitra", "task": task, "peak_rss_bytes": 3000 + index}
        for index, task in enumerate(TASKS)
    ]
    log = "[mitra-finetune] view=baseline epochs=50 elapsed=35.1s\n"
    _write(
        runs / FOOTPRINT_PEAKS[1],
        log + "\n".join(json.dumps(row) for row in mitra) + "\n",
    )
    timings = {
        family: {"peak_rss_bytes": size}
        for family, size in (
            ("fixed", 100),
            ("lightgbm", 200),
            ("catboost", 300),
            ("tabpfn", 400),
        )
    }
    _write(runs / "coreweave-263/benchmark/metrics.json", {"timings": timings})
    _write(
        runs / "coreweave-263/benchmark/kev-test.timing.json", {"peak_rss_bytes": 5400}
    )
    _write(runs / "coreweave-272/control.timing.json", {"peak_rss_bytes": 5420})
    _write(runs / "coreweave-431/autosegment.json", {"peak_memory_kib": 2})
    gpu = {"weights_gpu_gb": 16.74, "kv_cache_reserved_gb": 103.6}
    _write(runs / "coreweave-569/nimble-gpu.json", {"shipped": gpu, "ft": gpu})
    return runs


def test_footprints_combine_per_task_peaks_the_way_each_model_runs(
    tmp_path: Path,
) -> None:
    selected = {
        "image_qc": "lightgbm",
        "algorithm_selection": "fixed",
        "parameter_configuration": "catboost",
    }
    found = _footprints(_footprint_runs(tmp_path), selected)
    # The largest task is shown.
    assert found["tabdpt"]["memory"] == (602, "RAM")  # the pickle-free files
    assert found["realmlp"]["memory"] == (42, "RAM")
    assert found["tabdpt"]["storage"] == 7  # noqa: PLR2004
    assert found["mitra"]["memory"] == (3002, "RAM")
    # Fine-tuned weights for focus and algorithm, original for configuration.
    assert found["tabicl-validation-selected"]["memory"] == (751, "RAM")
    assert found["tabicl-pretrained"]["memory"] == (702, "RAM")
    # Models that reuse the pointer's forward pass show its memory.
    assert (
        found["residual"]["memory"] == found["kev-pointer"]["memory"] == (5000, "RAM")
    )
    assert found["autosegment"]["memory"] == (2048, "RAM")
    for name in ("nimble", "nimble2choice", "nimbleft"):
        assert found[name]["memory"] == (16_740_000_000, "GPU")
    # One model per task: sizes add up, memory is the largest.
    assert found["composed"]["storage"] == 200 + 10 + 30
    assert found["composed"]["memory"] == (300, "RAM")


def test_servers_that_loaded_different_weights_are_refused(tmp_path: Path) -> None:
    runs = _footprint_runs(tmp_path)
    _write(
        runs / "coreweave-569/nimble-gpu.json",
        {"shipped": {"weights_gpu_gb": 16.7}, "ft": {"weights_gpu_gb": 17.2}},
    )
    with pytest.raises(ValueError, match="different amounts"):
        _footprints(runs, {"a": "fixed"})


def test_uploaded_models_link_to_their_hugging_face_folder() -> None:
    assert set(HF_FOLDERS) <= set(MODELS)
    html = _model_definitions()
    assert html.count("Trained files on Hugging Face") == len(HF_FOLDERS)
    for folder in set(HF_FOLDERS.values()):
        assert f'href="{HF_REPO}/tree/main/{folder}"' in html
    # Models whose weights are upstream's have no folder to point at.
    assert not {"autosegment", "nimble", "tabicl-pretrained"} & set(HF_FOLDERS)
    assert HF_FOLDERS["tabdpt"] == "tabdpt"  # our context rows; weights are upstream's


def test_every_folder_linked_exists_in_the_release_layout(tmp_path: Path) -> None:
    from experiments.hf_release import FOUNDATION, SMALL_MODELS, TASKS, layout

    def touch(path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")

    for family in (*SMALL_MODELS, "tabpfn"):
        for task in TASKS:
            touch(tmp_path / "models" / family / task / "x")
    for folder in (
        "kev3",
        "kev-control",
        "mitra",
        "residual",
        "nimble-ft/best-adapter",
    ):
        touch(tmp_path / folder / "x")
    touch(tmp_path / "head.pt")
    touch(tmp_path / "tabicl" / "x")
    for family in FOUNDATION:
        touch(tmp_path / "safe" / family / "x")
    folders = {name.split("/")[0] for name in layout(tmp_path)}
    assert set(HF_FOLDERS.values()) <= folders


def test_the_pickle_free_table_compares_each_model_with_its_pickle(
    tmp_path: Path,
) -> None:
    runs = _footprint_runs(tmp_path)
    table = _safe_table(runs)
    body = table.split("<tbody>")[1]
    assert body.count("<tr>") == len(SAFE_FAMILIES)
    realmlp = body.split("RealMLP TD")[1].split("</tr>")[0]
    assert "1.0e-07" in realmlp
    assert "0 of 20" in realmlp  # five rows, four panels
    assert "4 of 4" in realmlp  # every panel score identical
    note = _safe_note(runs)
    assert "No choice changed" in note
    assert "never imported" in note
    rescored = _safe_rescore_table(runs)
    assert rescored.count("<tr>") == len(SAFE_FAMILIES) * len(SAFE_PANELS) + 1


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"imported": True}, "imported the pickle library"),
        ({"flips": 1}, "do not reproduce"),
        ({"score_gap": 0.01}, "do not reproduce"),
    ],
)
def test_files_that_do_not_reproduce_the_pickles_stop_the_build(
    tmp_path: Path, changes: dict, message: str
) -> None:
    runs = _footprint_runs(tmp_path)
    _write_safe(runs, **changes)
    with pytest.raises(ValueError, match=message):
        _safe_note(runs)


def _plot_inputs() -> tuple[dict, dict, dict, dict]:
    pilot = {
        "fixed": _pilot_score(0.4, 0.5),
        "lightgbm": _pilot_score(0.6, 0.5),
        "nimbleft": _pilot_score(0.5, 0.5),
        "kev3": _pilot_score(0.3, 0.5),
    }
    three_task = {
        "fixed": 0.7,
        "lightgbm": 0.75,
        "nimbleft": 0.72,
        "autosegment": Caveat(0.664, "Two parts, not three."),
        # kev3 is scored but was never measured for size, so it is left out
        "kev3": 0.6,
    }
    sizes = {
        "fixed": {"storage": 6_000, "memory": (156_000_000, "RAM")},
        "lightgbm": {"storage": 150_000, "memory": (228_000_000, "RAM")},
        "nimbleft": {"storage": 18_800_000_000, "memory": (16_700_000_000, "GPU")},
        "autosegment": {"storage": 58_000_000, "memory": (568_000_000, "RAM")},
    }
    gate = {"autosegment": {"overall": {"macro_f1": 0.54}}}
    return pilot, three_task, sizes, gate


def test_plot_points_carry_each_models_scores_and_cost() -> None:
    data = _plot_data(*_plot_inputs())
    points = {model["key"]: model for model in data["models"]}
    assert set(points) == {"fixed", "lightgbm", "nimbleft", "autosegment"}
    assert [task for task, _ in data["tasks"]] == [task for task, _ in PLOT_TASKS]
    lightgbm = points["lightgbm"]
    assert lightgbm["scores"]["overall"] == 0.75  # noqa: PLR2004
    assert lightgbm["scores"]["focus"] == 0.6  # noqa: PLR2004
    assert lightgbm["scores"]["algorithm"] == pytest.approx(0.8)
    assert lightgbm["storage"] == 150_000  # noqa: PLR2004
    assert lightgbm["memory_text"] == "228 MB RAM"
    assert lightgbm["gpu"] is False


def test_gpu_models_are_marked_and_log_axes_get_only_positive_numbers() -> None:
    points = _plot_data(*_plot_inputs())["models"]
    assert [m["key"] for m in points if m["gpu"]] == ["nimbleft"]
    assert all(m["storage"] > 0 and m["memory"] > 0 for m in points)
    pilot, three_task, sizes, gate = _plot_inputs()
    sizes["fixed"]["storage"] = 0
    with pytest.raises(ValueError, match="positive size"):
        _plot_data(pilot, three_task, sizes, gate)


def test_autosegment_is_in_the_focus_and_overall_plots_with_its_warning() -> None:
    autosegment = next(
        m for m in _plot_data(*_plot_inputs())["models"] if m["key"] == "autosegment"
    )
    assert autosegment["scores"] == {
        "overall": 0.664,
        "focus": 0.54,
        "algorithm": None,
        "configuration": None,
    }
    assert autosegment["note"] == "Two parts, not three."


def test_every_model_gets_its_own_far_apart_colour() -> None:
    assert len(set(PLOT_COLORS)) == len(PLOT_COLORS) == 20  # noqa: PLR2004
    assert all(re.fullmatch(r"#[0-9a-f]{6}", color) for color in PLOT_COLORS)
    colors = [m["color"] for m in _plot_data(*_plot_inputs())["models"]]
    assert len(set(colors)) == len(colors)
    # Every model the report can plot fits in the palette.
    assert len([key for key in MODELS if key != "nimble"]) <= len(PLOT_COLORS)


def test_more_models_than_colours_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("experiments.full_results.PLOT_COLORS", ("#111111", "#222222"))
    with pytest.raises(ValueError, match="more models than plot colours"):
        _plot_data(*_plot_inputs())


def test_plot_json_cannot_close_its_script_element() -> None:
    text = _plot_json({"label": "</script><b>&"})
    assert "<" not in text and ">" not in text and "&" not in text
    assert json.loads(text) == {"label": "</script><b>&"}


def test_the_site_inlines_the_plot_script_without_substituting_it(
    tmp_path: Path,
) -> None:
    template = tmp_path / "report.html"
    template.write_text("<script>$plot_script</script>")
    snapshot = tmp_path / "report.json.gz"
    snapshot.write_bytes(gzip.compress(b"{}"))
    output = tmp_path / "pages"
    build_site(output, snapshot=snapshot, template=template)
    html = (output / "index.html").read_text()
    assert "document.getElementById('plot-tip')" in html
    assert "$plot_script" not in html
    assert "Plotly" not in html  # plain SVG: no plot library is shipped


def test_cost_credit_runs_from_one_to_zero_on_a_log_scale() -> None:
    credit = _cost_credit({"a": 1_000, "b": 1_000_000, "c": 1_000_000_000})
    assert credit == pytest.approx({"a": 1.0, "b": 0.5, "c": 0.0})
    assert _cost_credit({"a": 5, "b": 5}) == {"a": 1.0, "b": 1.0}
    assert _cost_credit({}) == {}
    with pytest.raises(ValueError, match="positive size"):
        _cost_credit({"a": 0, "b": 5})


def test_total_score_is_half_score_and_a_quarter_each_of_storage_and_memory() -> None:
    _, three_task, sizes, _ = _plot_inputs()
    totals = _total_scores(three_task, sizes)
    assert set(totals) == {"fixed", "lightgbm", "nimbleft", "autosegment"}
    # Fixed recipe: the smallest storage (credit 1) and the smallest memory.
    assert totals["fixed"] == pytest.approx(0.5 * 0.7 + 0.25 * 1 + 0.25 * 1)
    # Nimble: the largest of both (credit 0), so half its score.
    assert totals["nimbleft"] == pytest.approx(0.5 * 0.72)
    # A score that carries a warning keeps the warning on its total.
    assert isinstance(totals["autosegment"], Caveat)
    assert totals["autosegment"].why == "Two parts, not three."
    assert totals["fixed"] > totals["lightgbm"]  # a smaller model with a lower score
    assert sum(TOTAL_WEIGHTS.values()) == 1.0


def test_a_model_with_no_size_or_no_score_has_no_total_and_says_why() -> None:
    _, three_task, sizes, _ = _plot_inputs()
    totals = _total_scores(three_task, sizes)
    assert "kev3" not in totals  # scored, but never measured for size
    cell = _total_cell("kev3", totals, three_task)
    assert isinstance(cell, Reason)
    assert "No storage or memory" in cell.why
    not_run = _total_cell("nimble", totals, {})
    assert isinstance(not_run, Reason)
    assert "wording was not saved" in not_run.why
    assert _total_cell("fixed", totals, three_task) == _number(totals["fixed"])


def test_the_plot_data_and_the_table_share_one_total_score() -> None:
    pilot, three_task, sizes, gate = _plot_inputs()
    totals = _total_scores(three_task, sizes)
    for model in _plot_data(pilot, three_task, sizes, gate)["models"]:
        assert model["total"] == _value_of(totals[model["key"]])


def test_the_total_note_states_the_weights_and_the_size_range() -> None:
    _, three_task, sizes, _ = _plot_inputs()
    note = _total_note(three_task, sizes)
    assert "50% the pilot three-task score" in note
    assert "25% a storage credit" in note
    assert "25% a memory credit" in note
    assert "from 6 KB to 18.8 GB" in note
    assert "from 156 MB to 16.7 GB" in note
    assert "only the models in this table" in note
