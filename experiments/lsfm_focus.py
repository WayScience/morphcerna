"""Compare frozen focus models on an independent light-sheet z-sweep panel.

The panel is the small test set of the light-sheet autofocus dataset
(figshare 10.6084/m9.figshare.18515108.v1, file test_small.zip, CC0 through
its Dryad parent 10.5061/dryad.s7h44j1mb, Li et al., Biomedical Optics
Express 12(8) 5214-5226, 2021). Fifty-one folders hold the same 30 image
locations at defocus offsets from -50 to +50 micrometers in 2 micrometer
steps (folder 26 is the publisher's 0 um in-focus folder). Publisher labels
are z offsets; binary in-focus labels below are a fixed derived mapping
(in-focus iff |offset| <= TOLERANCE_UM), recorded per plane in panel.json.
"""

import argparse
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import tifffile
from numpy.typing import NDArray

from experiments.pointer_residual import ARMS, _write_json, apply_frozen
from experiments.transfer import _read_probabilities, verify_predictions
from morphcerna.datasets import sha256
from morphcerna.evaluation import qc_metrics
from morphcerna.experiment import feature_vector
from morphcerna.features import extract_features
from morphcerna.models import CLASS_COUNTS, load_model

TASK = "image_qc"
ZIP_NAME = "test_small.zip"
ZIP_MD5 = "0536d61e6c0cb926c719bb315bd9bee8"
FOLDERS = 51
IMAGES = 30
ZERO_FOLDER = 26
STEP_UM_FLOAT = 2.0
TOLERANCE_UM = 2.0
MIN_FOLDERS = 3
PLANE_DIMENSIONS = 2
BASELINES = ("fixed", "lightgbm", "catboost", "tabpfn")
PREDICTIONS = ("kev-pointer", *ARMS, *BASELINES)


def offsets_um(folders: int, zero: int, step_um: float) -> NDArray:
    """Defocus offset per folder index, in micrometers."""
    if zero < 1 or folders < MIN_FOLDERS:
        raise ValueError("folder index and count must cover the sweep")
    indices = np.arange(1, folders + 1)
    return (indices - zero) * step_um


def panel_members(names: list[str]) -> list[tuple[int, str]]:
    """Map every archive member to its folder and series, or refuse."""
    pairs: dict[tuple[int, str], int] = {}
    seen: set[tuple[int, str]] = set()
    for name in names:
        if not name.endswith(".tiff"):
            continue
        folder, base = name.rsplit("/", 1)
        base, suffix = base.rsplit("_", 1)
        index = int(suffix.removesuffix(".tiff"))
        folder_index = int(folder.rsplit("/", 1)[-1])
        if index != folder_index:
            raise ValueError("archive plane suffix differs from its folder")
        identity = (folder_index, base)
        if identity in seen:
            raise ValueError("duplicate plane in the defocus sweep")
        seen.add(identity)
        pairs[identity] = len(name)
    folders = {folder for folder, _ in pairs}
    series = {series for _, series in pairs}
    if folders != set(range(1, FOLDERS + 1)) or len(pairs) != FOLDERS * IMAGES:
        raise ValueError("defocus archive is not a complete sweep")
    if len(series) != IMAGES or any(
        len({p for p in pairs if p[1] == s}) != FOLDERS for s in series
    ):
        raise ValueError("defocus series do not span every folder")
    return sorted(pairs)


def labels_at(offsets: NDArray, tolerance_um: float) -> NDArray:
    """Map publisher offsets to binary labels; 0 is in focus."""
    values = np.asarray(offsets, dtype=float)
    if tolerance_um <= 0 or not np.isfinite(values).all():
        raise ValueError("tolerance must be positive and offsets finite")
    return np.where(np.abs(values) <= tolerance_um, 0, 1).astype(int)


def defocus_errors(probabilities: dict[str, NDArray], offsets: NDArray) -> list[float]:
    """Absolute micrometers between each series' argmax and the true focus."""
    values = probabilities[TASK]
    if values.shape != (len(offsets), CLASS_COUNTS[TASK]):
        raise ValueError("focus probabilities must cover every sweep plane")
    planes = np.arange(len(offsets))
    folders = planes // IMAGES + 1
    if len(offsets) != FOLDERS * IMAGES or (
        sorted(set(folders.tolist())) != list(range(1, FOLDERS + 1))
    ):
        raise ValueError("planes must arrive as complete folder blocks")
    errors = []
    for rank in range(IMAGES):
        indices = rank + IMAGES * np.arange(FOLDERS)
        best = 1 + int(indices[int(np.argmax(values[indices, 0]))]) // IMAGES
        errors.append(abs((best - ZERO_FOLDER) * STEP_UM_FLOAT))
    return errors


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prepare(archive: Path, out: Path) -> None:
    if _md5(archive) != ZIP_MD5:
        raise ValueError("defocus archive MD5 differs from the pinned release")
    planes: list[NDArray] = []
    with zipfile.ZipFile(archive) as bundle:
        pairs = panel_members(bundle.namelist())
        for folder, series in pairs:
            member = f"test_small/{folder}/{series}_{folder:02d}.tiff"
            with tifffile.TiffFile(io.BytesIO(bundle.read(member))) as tif:
                image = tif.asarray()
            if (
                image.ndim != PLANE_DIMENSIONS
                or not image.size
                or image.dtype.kind not in "uif"
                or (not np.isfinite(image.astype(np.float64)).all())
            ):
                raise ValueError("sweep planes must be finite numeric 2D images")
            planes.append(image)
    if len(planes) != FOLDERS * IMAGES:
        raise ValueError("expected the complete 51x30 plane sweep")
    offsets = offsets_um(FOLDERS, ZERO_FOLDER, STEP_UM_FLOAT)
    x = np.array([feature_vector(extract_features(image)) for image in planes])
    out.mkdir(exist_ok=True)
    with (out / "inputs.npz").open("xb") as stream:
        np.savez_compressed(stream, image_qc=x)
    labels = labels_at(np.repeat(offsets, IMAGES), TOLERANCE_UM)
    _write_json(
        out / "panel.json",
        {
            "archive_md5": ZIP_MD5,
            "inputs_sha256": sha256(out / "inputs.npz"),
            "tolerance_um": TOLERANCE_UM,
            "planes": [
                {
                    "plane": i,
                    "folder": folder,
                    "series": series,
                    "offset_um": offsets[folder - 1],
                    "in_focus": bool(labels[i]),
                }
                for i, (folder, series) in enumerate(pairs)
            ],
        },
    )


def _inputs(out: Path) -> tuple[dict, NDArray]:
    panel = json.loads((out / "panel.json").read_text())
    if sha256(out / "inputs.npz") != panel["inputs_sha256"]:
        raise ValueError("input checksum differs from frozen defocus panel")
    with np.load(out / "inputs.npz", allow_pickle=False) as data:
        x = data[TASK]
    if x.shape[0] != len(panel["planes"]):
        raise ValueError("panel rows differ from frozen defocus panel")
    return panel, x


def _predict(args: argparse.Namespace) -> None:
    _, x = _inputs(args.run)
    scores = load_model(args.models / args.family / TASK, checkpoint=args.checkpoint)
    with (args.run / f"{args.family}.npz").open("xb") as stream:
        np.savez_compressed(stream, image_qc=scores.predict_proba(x))


def _focus_probabilities(path: Path, count: int) -> dict[str, NDArray]:
    values = _read_probabilities(path)
    if values.keys() != {TASK} or values[TASK].shape != (count, CLASS_COUNTS[TASK]):
        raise ValueError(f"wrong focus prediction shape: {path.name}")
    p = values[TASK]
    if (
        not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
        or not np.allclose(p.sum(axis=1), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError(f"invalid focus probabilities: {path.name}")
    return values


def _freeze(run: Path, correction: Path, digest: str) -> None:
    if sha256(correction) != digest:
        raise ValueError("frozen correction checksum differs")
    _, x = _inputs(run)
    prior = _focus_probabilities(run / "kev-pointer.npz", len(x))
    models = json.loads(correction.read_text())["models"]
    for arm in ARMS:
        p = apply_frozen(models[arm], {TASK: x}, prior)
        with (run / f"{arm}.npz").open("xb") as stream:
            np.savez_compressed(stream, image_qc=p[TASK])
    hashes = {}
    for arm in PREDICTIONS:
        path = run / f"{arm}.npz"
        _focus_probabilities(path, len(x))
        hashes[arm] = sha256(path)
    _write_json(
        run / "predictions.json",
        {
            "panel_sha256": sha256(run / "panel.json"),
            "inputs_sha256": sha256(run / "inputs.npz"),
            "correction_sha256": digest,
            "predictions": hashes,
        },
    )


def _score(run: Path, output: Path) -> None:
    panel, _ = _inputs(run)
    frozen = json.loads((run / "predictions.json").read_text())
    if (
        sha256(run / "panel.json") != frozen["panel_sha256"]
        or panel["inputs_sha256"] != frozen["inputs_sha256"]
    ):
        raise ValueError("panel has changed since predictions were frozen")
    p = verify_predictions(
        {arm: run / f"{arm}.npz" for arm in PREDICTIONS}, frozen["predictions"]
    )
    offsets = np.array([plane["offset_um"] for plane in panel["planes"]], dtype=float)
    y = labels_at(offsets, panel["tolerance_um"])
    groups = np.array([plane["series"] for plane in panel["planes"]])
    in_focus = int((y == 0).sum())
    stats = {
        "models": {arm: qc_metrics(y, values[TASK]) for arm, values in p.items()},
        "defocus_errors": {
            arm: defocus_errors(values, offsets) for arm, values in p.items()
        },
        "in_focus_planes": in_focus,
        "series_counts": dict(Counter(groups)),
        "n": len(offsets),
    }
    _write_json(
        output,
        {
            "scope": "independent light-sheet z-sweep, no fitting or selection",
            "tolerance_um": panel["tolerance_um"],
            "scores": stats,
            "prediction_receipt_sha256": sha256(run / "predictions.json"),
        },
    )


def main() -> None:
    """Separate feature extraction, frozen predictions, and offset scoring."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    for stage in ("prepare", "predict", "freeze", "score"):
        command = sub.add_parser(stage)
        command.add_argument("run", type=Path)
        if stage == "prepare":
            command.add_argument("archive", type=Path)
        if stage == "predict":
            command.add_argument("models", type=Path)
            command.add_argument("family", choices=BASELINES)
            command.add_argument("--checkpoint", type=Path)
        if stage == "freeze":
            command.add_argument("correction", type=Path)
            command.add_argument("digest")
        if stage == "score":
            command.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.stage == "prepare":
        _prepare(args.archive, args.run)
    elif args.stage == "predict":
        _predict(args)
    elif args.stage == "freeze":
        _freeze(args.run, args.correction, args.digest)
    else:
        _score(args.run, args.output)


if __name__ == "__main__":
    main()
