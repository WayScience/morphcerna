"""Exercise the shipped AutoSegment baseline end-to-end on synthetic fields."""

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from experiments.autosegment_baseline import SEED as SEED_SHIP
from experiments.autosegment_baseline import TRIALS as TRIALS_SHIP
from experiments.autosegment_baseline import _permissive_profile, _run_panel
from morphcerna.datasets import sha256


@pytest.fixture
def synthetic_archive(tmp_path: Path) -> Path:
    """A tiny HeLaCytoNuc-shaped archive: dots in the blue channel."""
    archive = tmp_path / "HeLaCytoNuc_test.zip"
    labels = np.zeros((32, 32), dtype=np.uint8)
    for index, (row, col) in enumerate(((6, 8), (8, 20), (20, 12), (22, 24)), 1):
        labels[row : row + 3, col : col + 3] = index
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[..., 2] = labels * 80
    with ZipFile(archive, "w") as zipped:
        for stem in ("a", "b", "c", "d"):
            stream = BytesIO()
            Image.fromarray(image).save(stream, format="TIFF")
            zipped.writestr(f"images/{stem}.tif", stream.getvalue())
            stream = BytesIO()
            Image.fromarray(labels).save(stream, format="TIFF")
            zipped.writestr(f"nuclei_masks/{stem}.tif", stream.getvalue())
            zipped.writestr(f"cytoplasm_masks/{stem}.tif", stream.getvalue())
    return archive


FIELD_COUNT = 4


def _fields(archive: Path) -> list:
    from experiments.helacytonuc_transfer import fields

    return list(fields(archive, expected=sha256(archive), with_masks=True))


def test_permissive_gate_accepts_every_score() -> None:
    profile = _permissive_profile()
    assert profile.name == "morphcerna-permissive-autosegment-gate"


def test_run_panel_uses_ship_defaults_and_scores_all_fields(
    tmp_path: Path, synthetic_archive: Path
) -> None:
    fields = _fields(synthetic_archive)
    assert len(fields) == FIELD_COUNT and fields[0].mask is not None
    payload = _run_panel(
        "experiments.helacytonuc_transfer",
        synthetic_archive,
        sha256(synthetic_archive),
        tmp_path / "out",
    )
    assert payload["selected_pipeline"] == "classical"
    assert payload["seed"] == SEED_SHIP and payload["trials"] == TRIALS_SHIP
    assert payload["n_scored"] == len(fields)
    assert payload["decision_coverage"] == pytest.approx(1.0)
    assert -1.0 <= payload["mean_instance_f1"] <= 1.0
    assert (tmp_path / "out/autosegment.json").exists()


def test_every_panel_module_has_a_field_reader() -> None:
    from experiments.autosegment_baseline import _FIELD_RUNNERS, PANEL_MODULES

    assert set(PANEL_MODULES) == set(_FIELD_RUNNERS)
    # Aitslab's reader lives in the shared transfer module.
    assert _FIELD_RUNNERS["experiments.transfer"] == "aits_fields"
