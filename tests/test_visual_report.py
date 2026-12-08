"""Static report serialization and asset integrity tests."""

import json
from pathlib import Path

import pytest

from experiments.visual_report import _inline_json, _validate_assets


def test_inline_data_cannot_end_the_json_script() -> None:
    payload = {"label": "</script><script>alert(1)</script>&$styles"}
    encoded = _inline_json(payload)
    assert "</script" not in encoded
    assert "&" not in encoded
    assert json.loads(encoded) == payload


def test_validate_assets_rejects_unknown_paths_before_reading(tmp_path: Path) -> None:
    (tmp_path / "unlisted.png").write_bytes(b"do not copy me")
    with pytest.raises(ValueError, match="unsafe preview path"):
        _validate_assets(tmp_path, {"assets/../unlisted.png": "ignored"})


def test_validate_assets_rejects_checksum_drift(tmp_path: Path) -> None:
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "q00.png").write_bytes(b"incomplete or replaced")
    with pytest.raises(ValueError, match="checksum mismatch"):
        _validate_assets(tmp_path, {"assets/q00.png": "0" * 64})
