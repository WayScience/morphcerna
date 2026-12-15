"""Pickle-free model files: written, read back, and compared with the originals."""

import importlib.util
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("safetensors")

from experiments import safe_weights as module
from experiments.safe_weights import (
    SETTINGS,
    WEIGHTS,
    _quantile_normal,
    _softmax,
    export_model,
    load,
)

ROWS = 80
FEATURES = 11
TOLERANCE = 5e-6


def _data(seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(ROWS, FEATURES)) * np.arange(1, FEATURES + 1)
    y = (x[:, 0] + 0.5 * x[:, 3] + rng.normal(size=ROWS) > 0).astype(np.int64)
    return x, y


def _context(path: Path, x: np.ndarray, y: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, x=x, y=y)
    return path


def _roundtrip(tmp_path: Path, family: str, model: object, **extra: Path) -> tuple:
    x, y = _data()
    pickled = tmp_path / "estimator.pkl"
    with pickled.open("xb") as stream:
        pickle.dump(model, stream)
    context = _context(tmp_path / "context.npz", x, y)
    receipt = export_model(family, pickled, context, tmp_path / "safe", **extra)
    return receipt, x


def test_quantile_transform_matches_scikit_learn_with_ties_and_outliers() -> None:
    from sklearn.preprocessing import QuantileTransformer

    rng = np.random.default_rng(0)
    train = rng.normal(size=(120, 4)).astype(np.float32)
    train[:40, 1] = 2.0  # repeated values
    fitted = QuantileTransformer(n_quantiles=10, output_distribution="normal")
    fitted.fit(train)
    probe = np.vstack([train, np.full((1, 4), 50.0), np.full((1, 4), -50.0)])
    probe = probe.astype(np.float32)
    expected = fitted.transform(probe)
    found = _quantile_normal(
        probe, np.asarray(fitted.quantiles_), np.asarray(fitted.references_)
    )
    assert found.dtype == np.float32
    assert np.abs(found - expected).max() < TOLERANCE


def test_softmax_rows_sum_to_one_and_do_not_overflow() -> None:
    values = _softmax(np.array([[1000.0, 1001.0], [0.0, 0.0]]))
    assert values.sum(axis=1) == pytest.approx([1.0, 1.0])
    assert values[1].tolist() == [0.5, 0.5]


def test_an_unknown_format_or_family_is_refused(tmp_path: Path) -> None:
    from safetensors.numpy import save_file  # ty: ignore[import-not-found]

    save_file({"a": np.zeros(1)}, str(tmp_path / WEIGHTS))
    for document, message in (
        ({"format": 9, "family": "tabm"}, "unknown format"),
        ({"format": module.FORMAT, "family": "lasso"}, "unknown family"),
    ):
        (tmp_path / SETTINGS).write_text(json.dumps(document))
        with pytest.raises(ValueError, match=message):
            load(tmp_path)


def test_realmlp_without_the_default_layout_is_refused() -> None:
    config = {"act": "relu", "add_front_scale": True, "hidden_sizes": [8]}
    model = SimpleNamespace(alg_interface_=SimpleNamespace(config=config))
    with pytest.raises(ValueError, match="default RealMLP layout"):
        module._realmlp_export(model)


def test_realmlp_files_predict_like_the_pickle_without_pytabkit(
    tmp_path: Path,
) -> None:
    pytabkit = pytest.importorskip("pytabkit")
    x, y = _data()
    model = pytabkit.RealMLP_TD_Classifier(random_state=1, device="cpu", n_epochs=20)
    model.fit(x, y)
    receipt, _ = _roundtrip(tmp_path, "realmlp", model)
    assert receipt["max_abs_difference_on_context_rows"] < TOLERANCE
    assert receipt["argmax_flips_on_context_rows"] == 0
    files = sorted(path.name for path in (tmp_path / "safe").iterdir())
    assert files == [SETTINGS, WEIGHTS]
    # New rows, including a value far outside the training range.
    probe = _data(seed=9)[0]
    probe[0, 0] = 1e4
    reloaded = load(tmp_path / "safe")
    assert np.abs(reloaded.predict_proba(probe) - model.predict_proba(probe)).max() < (
        TOLERANCE
    )


def test_tabm_files_predict_like_the_pickle_without_pytabkit(tmp_path: Path) -> None:
    pytabkit = pytest.importorskip("pytabkit")
    x, y = _data()
    model = pytabkit.TabM_D_Classifier(random_state=1, device="cpu", n_epochs=20)
    model.fit(x, y)
    receipt, _ = _roundtrip(tmp_path, "tabm", model)
    assert receipt["max_abs_difference_on_context_rows"] < TOLERANCE
    assert receipt["argmax_flips_on_context_rows"] == 0
    probe = _data(seed=9)[0]
    probe[0, 0] = 1e4
    reloaded = load(tmp_path / "safe")
    assert np.abs(reloaded.predict_proba(probe) - model.predict_proba(probe)).max() < (
        TOLERANCE
    )


def test_settings_files_name_no_local_paths(tmp_path: Path) -> None:
    pytabkit = pytest.importorskip("pytabkit")
    x, y = _data()
    model = pytabkit.TabM_D_Classifier(random_state=1, device="cpu", n_epochs=5)
    model.fit(x, y)
    _roundtrip(tmp_path, "tabm", model)
    text = (tmp_path / "safe" / SETTINGS).read_text()
    assert str(tmp_path) not in text
    assert "/home/" not in text
    assert "converted_from_pickle_sha256" in text


def test_loading_realmlp_or_tabm_never_imports_pytabkit(tmp_path: Path) -> None:
    pytabkit = pytest.importorskip("pytabkit")
    x, y = _data()
    model = pytabkit.TabM_D_Classifier(random_state=1, device="cpu", n_epochs=5)
    model.fit(x, y)
    _roundtrip(tmp_path, "tabm", model)
    code = (
        "import sys, numpy as np\n"
        "from experiments.safe_weights import load\n"
        f"m = load(__import__('pathlib').Path({str(tmp_path / 'safe')!r}))\n"
        f"m.predict_proba(np.zeros((3, {FEATURES})))\n"
        "assert 'pytabkit' not in sys.modules\n"
    )
    root = Path(module.__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": str(root)},
    )
    assert result.returncode == 0, result.stderr


def _upstream_weights() -> Path | None:
    """The cached upstream TabDPT file, or None when it cannot be had offline."""
    if importlib.util.find_spec("tabdpt") is None:
        return None
    from tabdpt.estimator import TabDPTEstimator  # ty: ignore[import-not-found]

    try:
        return Path(TabDPTEstimator.download_weights())
    except Exception:  # no cached upstream file, no network
        return None


@pytest.mark.skipif(
    _upstream_weights() is None, reason="upstream TabDPT weights are not available"
)
def test_tabdpt_files_hold_the_rows_and_the_upstream_hash(tmp_path: Path) -> None:
    import tabdpt  # ty: ignore[import-not-found]

    weights = _upstream_weights()
    assert weights is not None
    x, y = _data()
    model = tabdpt.TabDPTClassifier(device="cpu", use_flash=False, compile=False)
    model.fit(x, y)
    receipt, _ = _roundtrip(tmp_path, "tabdpt", model, tabdpt_weights=weights)
    assert receipt["max_abs_difference_on_context_rows"] < TOLERANCE
    document = json.loads((tmp_path / "safe" / SETTINGS).read_text())
    assert document["upstream"]["sha256"] == module.sha256(weights)
    assert document["upstream"]["repo"] == "Layer6/TabDPT"
    assert (tmp_path / "safe" / WEIGHTS).stat().st_size < weights.stat().st_size / 100
    # A different upstream file is refused.
    other = tmp_path / "other.safetensors"
    other.write_bytes(b"not the upstream file")
    with pytest.raises(ValueError, match="differ from the recorded file"):
        load(tmp_path / "safe", other)
