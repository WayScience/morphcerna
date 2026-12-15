"""Tests for the storage and peak-memory measurements."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from experiments import model_footprint
from experiments.model_footprint import (
    MANIFEST,
    _files,
    _impute,
    sizes,
    sizes_safe,
)

HELPER_BYTES = 150 * 1024 * 1024


def test_files_counts_every_file_but_skips_caches_and_mac_sidecars(
    tmp_path: Path,
) -> None:
    (tmp_path / "weights").mkdir()
    (tmp_path / "weights" / "model.bin").write_bytes(b"x" * 10)
    (tmp_path / "weights" / "._model.bin").write_bytes(b"x" * 99)
    (tmp_path / "weights" / ".cache").mkdir()
    (tmp_path / "weights" / ".cache" / "blob").write_bytes(b"x" * 99)
    assert [p.name for p in _files(tmp_path / "weights")] == ["model.bin"]


def test_a_missing_file_stops_the_measurement(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        _files(tmp_path / "absent")


def test_sizes_sum_the_listed_files_for_each_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "one").write_bytes(b"1" * 7)
    (tmp_path / "two").write_bytes(b"2" * 5)
    monkeypatch.setattr(model_footprint, "MANIFEST", {"m": ["a", "two"]})
    out = tmp_path / "sizes.json"

    class Args:
        base = tmp_path
        out = tmp_path / "sizes.json"

    sizes(Args())  # ty: ignore[invalid-argument-type]
    result = json.loads(out.read_text())["m"]
    assert result["bytes"] == sum(result["files"].values())
    assert result["files"] == {"a/one": 7, "two": 5}


def test_every_model_in_the_report_has_a_file_list() -> None:
    assert {
        "fixed",
        "tabdpt",
        "mitra",
        "nimbleft",
        "kev-pointer",
        "autosegment",
    } <= set(MANIFEST)
    assert all(entries for entries in MANIFEST.values())


def test_missing_measurements_are_filled_with_each_columns_median() -> None:
    import numpy as np

    x = np.array([[1.0, np.nan], [3.0, 4.0], [np.inf, 6.0]])
    filled = _impute(x)
    assert filled.tolist() == [[1.0, 5.0], [3.0, 4.0], [2.0, 6.0]]


def test_peak_memory_counts_a_helper_process_the_model_started() -> None:
    """In a fresh process, a 150 MB child shows up in the reported peak."""
    helper = "x = bytearray(150 * 1024 * 1024); x[::4096] = b'1' * len(x[::4096])"
    program = (
        "import subprocess, sys\n"
        f"subprocess.run([sys.executable, '-c', {helper!r}], check=True)\n"
        "from experiments.model_footprint import _rss_bytes\n"
        "print(_rss_bytes())\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", program],
        check=True,
        capture_output=True,
        text=True,
        cwd=Path(__file__).parents[1],
    )
    assert int(done.stdout) > HELPER_BYTES


def test_safe_sizes_count_the_upstream_tabdpt_file_that_prediction_reads(
    tmp_path: Path,
) -> None:
    for family, size in (("realmlp", 3), ("tabm", 4), ("tabdpt", 2)):
        (tmp_path / "safe" / family / "task").mkdir(parents=True)
        (tmp_path / "safe" / family / "task" / "model.safetensors").write_bytes(
            b"x" * size
        )
    weights = tmp_path / "tabdpt1_3.safetensors"
    weights.write_bytes(b"u" * 100)

    class Args:
        safe = tmp_path / "safe"
        out = tmp_path / "sizes-safe.json"
        upstream = weights

    sizes_safe(Args())  # ty: ignore[invalid-argument-type]
    result = json.loads(Args.out.read_text())
    assert result["realmlp"]["bytes"] == 3  # noqa: PLR2004
    assert result["tabm"]["bytes"] == 4  # noqa: PLR2004
    assert result["tabdpt"]["bytes"] == 102  # noqa: PLR2004
    assert "upstream/tabdpt1_3.safetensors" in result["tabdpt"]["files"]
