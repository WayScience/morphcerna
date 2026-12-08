"""
Tests for the cli module.
"""

import json
import subprocess
from pathlib import Path

import numpy as np
import tifffile


def test_evaluate_cli_prints_three_json_recommendations(tmp_path: Path) -> None:
    image = tmp_path / "DNA field.tif"
    tifffile.imwrite(image, np.arange(4096, dtype=np.uint16).reshape(64, 64))
    p = subprocess.run(
        ["morphcerna", "evaluate", str(image)],
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )
    result = json.loads(p.stdout)
    assert set(result) == {"image_qc", "algorithm_selection", "parameter_configuration"}


def test_cli_rejects_path_in_model_selection(tmp_path: Path) -> None:
    selection = tmp_path / "selection.json"
    selection.write_text(
        json.dumps(
            {
                "image_qc": "../outside",
                "algorithm_selection": "fixed",
                "parameter_configuration": "fixed",
            }
        )
    )
    output = subprocess.run(
        ["morphcerna", "evaluate", "never-read.tif", "--selection", str(selection)],
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert output.returncode != 0
    assert "unsupported model family for image_qc" in output.stderr
    assert not output.stdout


def test_show_message_cli(my_data: str) -> None:
    """
    Test the show_message function from the CLI.
    """

    output = subprocess.run(
        ["uv", "run", "morphcerna", "show_message", "--message='Hello terminal!'"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Hello terminal!" in str(output.stdout)
