"""Pickle-free copies of the fitted RealMLP, TabM and TabDPT models.

A Python pickle can run code when it is loaded, so the fitted files of these
three models are not safe to share. This module writes each fitted model as

- ``model.safetensors``: the numbers (network weights, quantile tables, or the
  context rows an in-context model reads), and
- ``model.json``: the settings needed to use them, in plain text.

``load`` reads both files and predicts without unpickling anything. RealMLP and
TabM run on NumPy alone. TabDPT needs its own package and the upstream TabDPT
weights, which we do not copy; the JSON file records the upstream file's hash.

The export step reads our own pickles, so it needs the library that made them
(pytabkit, tabdpt). The load and verify steps do not import pytabkit.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from safetensors.numpy import load_file, save_file  # ty: ignore[import-not-found]

FORMAT = 1
FAMILIES = ("realmlp", "tabm", "tabdpt")
TASKS = ("image_qc", "algorithm_selection", "parameter_configuration")
WEIGHTS = "model.safetensors"
SETTINGS = "model.json"
SELU_ALPHA = 1.6732632423543772848170429916717
SELU_SCALE = 1.0507009873554804934193349852946
BOUNDS_THRESHOLD = 1e-7  # scikit-learn's QuantileTransformer constant
EVAL_BATCH = 1024  # TabM predicts in blocks of this many rows
LOG_FLOOR = 1e-30  # keeps log() finite when a probability is zero
UPSTREAM_TABDPT = {"repo": "Layer6/TabDPT", "file": "tabdpt1_3.safetensors"}


def sha256(path: Path) -> str:
    """Return the SHA-256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _numpy(tensor: Any) -> NDArray:  # noqa: ANN401
    return np.ascontiguousarray(tensor.detach().cpu().numpy())


def _softmax(values: NDArray) -> NDArray:
    shifted = values - values.max(axis=-1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / exponent.sum(axis=-1, keepdims=True)


# --- RealMLP ---------------------------------------------------------------


def _realmlp_names(hidden: int) -> dict[str, str]:
    """Map pytabkit's layer paths to plain names, for a network of `hidden` blocks."""
    names = {
        "tfms.0.layers.0.tfms.1.tfms.1.bias": "front_bias",
        "tfms.0.layers.0.tfms.1.tfms.2.scale": "front_scale",
        "tfms.0.layers.0.tfms.2.weight_1": "plr_weight_1",
        "tfms.0.layers.0.tfms.2.weight_2": "plr_weight_2",
        "tfms.0.layers.0.tfms.2.bias_1": "plr_bias_1",
        "tfms.0.layers.0.tfms.2.bias_2": "plr_bias_2",
        "tfms.1.tfms.1.ls_dist": "label_smoothing",
    }
    for block in range(hidden):
        prefix = f"tfms.2.tfms.{block}.tfms."
        offset = 0
        if block == 0:  # the first block starts with a per-feature scale
            names[f"{prefix}0.scale"] = "block0_scale"
            offset = 1
        names[f"{prefix}{offset}.weight"] = f"block{block}_weight"
        names[f"{prefix}{offset + 1}.bias"] = f"block{block}_bias"
        names[f"{prefix}{offset + 2}.weight"] = f"block{block}_activation"
    prefix = f"tfms.2.tfms.{hidden}.tfms."
    names[f"{prefix}0.weight"] = "output_weight"
    names[f"{prefix}1.bias"] = "output_bias"
    return names


def _realmlp_export(model: Any) -> tuple[dict[str, NDArray], dict]:  # noqa: ANN401
    interface = model.alg_interface_
    config = interface.config
    if config["act"] != "selu" or not config["add_front_scale"]:
        raise ValueError("only the default RealMLP layout is supported")
    hidden = len(config["hidden_sizes"])
    net = interface.model.model
    state = {key: _numpy(value) for key, value in net.state_dict().items()}
    names = _realmlp_names(hidden)
    if set(state) != set(names):
        raise ValueError(
            f"unexpected RealMLP tensors: {sorted(set(state) ^ set(names))}"
        )
    tensors = {names[key]: value for key, value in state.items()}
    clip = net.tfms[0].layers[0].tfms[1].tfms[3].f
    if clip.func.__name__ != "smooth_clip_func":
        raise ValueError("unexpected RealMLP input function")
    plr = net.tfms[0].layers[0].tfms[2]
    blocks = net.tfms[2].tfms
    factors = []
    for index in range(hidden + 1):
        weight_at = 1 if index == 0 else 0  # block 0 starts with a scale layer
        factors.append(float(blocks[index].tfms[weight_at].factor))
    for index in range(hidden):
        activation = blocks[index].tfms[3 if index == 0 else 2].f
        if activation.__name__ != "selu":
            raise ValueError("only the SELU activation is supported")
    settings = {
        "hidden_blocks": hidden,
        "smooth_clip_max_abs_value": float(clip.keywords["max_abs_value"]),
        "plr_activation": plr.plr_act_name,
        "plr_densenet": bool(plr.plr_use_densenet),
        "weight_factors": factors,
        "activation": "selu",
    }
    return tensors, settings


class RealMLP:
    """RealMLP TD classifier, run with NumPy from saved tensors."""

    def __init__(self, tensors: dict[str, NDArray], settings: dict) -> None:
        """Keep the tensors and the settings that go with them."""
        self.t = tensors
        self.s = settings

    def predict_proba(self, x: NDArray) -> NDArray:
        """Return class probabilities for rows of features."""
        t, s = self.t, self.s
        x = np.asarray(x, dtype=np.float32)[None]  # one network: (1, rows, features)
        x = (x + t["front_bias"]) * t["front_scale"]
        limit = s["smooth_clip_max_abs_value"]
        x = x / np.sqrt(1 + (1 / (limit**2)) * x**2)
        original = x
        z = np.swapaxes(x, -1, -2)[..., None]  # (1, features, rows, 1)
        z = 2 * np.pi * np.matmul(z, t["plr_weight_1"]) + t["plr_bias_1"]
        z = np.matmul(np.cos(z), t["plr_weight_2"]) + t["plr_bias_2"]
        if s["plr_activation"] == "relu":
            z = np.maximum(z, 0)
        elif s["plr_activation"] != "linear":
            raise ValueError(f"unknown PLR activation {s['plr_activation']}")
        z = np.swapaxes(z, -2, -3)
        x = z.reshape(*z.shape[:-2], z.shape[-2] * z.shape[-1])
        if s["plr_densenet"]:
            x = np.concatenate([x, original], axis=-1)
        factors = s["weight_factors"]
        for block in range(s["hidden_blocks"]):
            if block == 0:
                x = x * t["block0_scale"]
            x = np.float32(factors[block]) * np.matmul(x, t[f"block{block}_weight"])
            x = x + t[f"block{block}_bias"]
            weight = t[f"block{block}_activation"]
            soft = SELU_SCALE * (
                np.maximum(x, 0) + np.minimum(0, SELU_ALPHA * np.expm1(x))
            )
            x = x + (soft - x) * weight
        last = s["hidden_blocks"]
        x = np.float32(factors[last]) * np.matmul(x, t["output_weight"])
        x = x + t["output_bias"]
        return _softmax(x).mean(axis=0)


# --- TabM ------------------------------------------------------------------


def _tabm_export(model: Any) -> tuple[dict[str, NDArray], dict]:  # noqa: ANN401
    node = model.alg_interface_.sub_split_interfaces[0]
    config = node.config
    if config["arch_type"] != "tabm" or config["num_emb_type"] != "none":
        raise ValueError("only the default TabM layout is supported")
    state = {key: _numpy(value) for key, value in node.model_.state_dict().items()}
    blocks = sum(key.endswith(".0.weight") for key in state if "blocks" in key)
    tensors = {}
    for block in range(blocks):
        for part in ("weight", "r", "s", "bias"):
            tensors[f"block{block}_{part}"] = state[f"backbone.blocks.{block}.0.{part}"]
    tensors["output_weight"] = state["output.weight"]
    tensors["output_bias"] = state["output.bias"]
    if len(state) != len(tensors):
        raise ValueError("unexpected TabM tensors")
    transforms = node.tfm_.tfms
    if len(transforms) != 1:
        raise ValueError("expected one input transform")
    quantile = transforms[0].tfms.normalizer_
    if quantile.output_distribution != "normal":
        raise ValueError("expected a normal quantile transform")
    tensors["quantiles"] = np.ascontiguousarray(quantile.quantiles_)
    tensors["references"] = np.ascontiguousarray(quantile.references_)
    tensors["column_mask"] = _numpy(node.num_col_mask_).astype(np.uint8)
    settings = {
        "blocks": blocks,
        "ensemble_members": int(config["tabm_k"]),
        "classes_out": int(node.n_classes_),
    }
    return tensors, settings


def _quantile_normal(x: NDArray, quantiles: NDArray, references: NDArray) -> NDArray:
    """Repeat scikit-learn's QuantileTransformer(output_distribution='normal')."""
    from scipy.special import ndtri

    result = np.array(x, dtype=np.float32, copy=True)
    clip_min = ndtri(BOUNDS_THRESHOLD - np.spacing(1))
    clip_max = ndtri(1 - (BOUNDS_THRESHOLD - np.spacing(1)))
    for feature in range(result.shape[1]):
        column = result[:, feature]
        points = quantiles[:, feature]
        lower = column - BOUNDS_THRESHOLD < points[0]
        upper = column + BOUNDS_THRESHOLD > points[-1]
        finite = ~np.isnan(column)
        seen = column[finite]
        column[finite] = 0.5 * (
            np.interp(seen, points, references)
            - np.interp(-seen, -points[::-1], -references[::-1])
        )
        column[upper] = 1
        column[lower] = 0
        result[:, feature] = np.clip(ndtri(column), clip_min, clip_max)
    return result


class TabM:
    """TabM classifier, run with NumPy from saved tensors."""

    def __init__(self, tensors: dict[str, NDArray], settings: dict) -> None:
        """Keep the tensors and the settings that go with them."""
        self.t = tensors
        self.s = settings

    def predict_proba(self, x: NDArray) -> NDArray:
        """Return class probabilities for rows of features."""
        t, s = self.t, self.s
        x = _quantile_normal(
            np.asarray(x, dtype=np.float32), t["quantiles"], t["references"]
        )
        x = x[:, t["column_mask"].astype(bool)]
        members = s["ensemble_members"]
        logits = []
        for start in range(0, len(x), EVAL_BATCH):
            chunk = x[start : start + EVAL_BATCH]
            h = np.broadcast_to(chunk[:, None], (len(chunk), members, x.shape[1]))
            for block in range(s["blocks"]):
                h = h * t[f"block{block}_r"]
                h = h @ t[f"block{block}_weight"].T
                h = h * t[f"block{block}_s"]
                h = np.maximum(h + t[f"block{block}_bias"], 0)
            h = np.swapaxes(np.swapaxes(h, 0, 1) @ t["output_weight"], 0, 1)
            logits.append(h + t["output_bias"])
        merged = _softmax(np.concatenate(logits)).mean(axis=1)
        return _softmax(np.log(merged + LOG_FLOOR))


# --- TabDPT ----------------------------------------------------------------


class TabDPT:
    """TabDPT classifier: the context rows plus the upstream weights, by hash."""

    def __init__(
        self, tensors: dict[str, NDArray], settings: dict, weights: Path | None = None
    ) -> None:
        """Build the upstream estimator and give it the saved context rows.

        Args:
            tensors: The saved ``x`` and ``y`` context rows.
            settings: The saved settings, with the upstream file's hash.
            weights: The upstream ``tabdpt1_3.safetensors`` file. When missing,
                the tabdpt package fetches it from the Hugging Face hub.
        """
        import tabdpt  # ty: ignore[import-not-found]

        if weights is not None and sha256(weights) != settings["upstream"]["sha256"]:
            raise ValueError("upstream TabDPT weights differ from the recorded file")
        self.model = tabdpt.TabDPTClassifier(
            device="cpu",
            use_flash=False,
            compile=False,
            model_weight_path=None if weights is None else str(weights),
        )
        self.model.fit(tensors["x"], tensors["y"].astype(np.int64))

    def predict_proba(self, x: NDArray) -> NDArray:
        """Return class probabilities for rows of features."""
        return self.model.predict_proba(x)


# --- files -----------------------------------------------------------------


def load(folder: Path, weights: Path | None = None) -> RealMLP | TabM | TabDPT:
    """Read a model folder written by ``export_model``. Nothing is unpickled."""
    settings = json.loads((folder / SETTINGS).read_text())
    if settings["format"] != FORMAT:
        raise ValueError(f"unknown format {settings['format']}")
    tensors = load_file(str(folder / WEIGHTS))
    family = settings["family"]
    if family == "realmlp":
        return RealMLP(tensors, settings["settings"])
    if family == "tabm":
        return TabM(tensors, settings["settings"])
    if family == "tabdpt":
        return TabDPT(tensors, settings, weights)
    raise ValueError(f"unknown family {family}")


def _tabdpt_export(
    model: Any,  # noqa: ANN401
    context: dict[str, NDArray],
    weights: Path,
) -> tuple[dict[str, NDArray], dict]:
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    x, y = context["x"], context["y"]
    prepared = StandardScaler().fit_transform(
        SimpleImputer(strategy="mean").fit_transform(x)
    )
    if not np.array_equal(prepared, model.X_train) or not np.array_equal(
        y, model.y_train
    ):
        raise ValueError("the pickle's context is not the given rows")
    tensors = {"x": np.ascontiguousarray(x), "y": np.ascontiguousarray(y)}
    revision = weights.parent.name
    settings = {
        "upstream": {
            **UPSTREAM_TABDPT,
            "revision": revision,
            "sha256": sha256(weights),
            "bytes": weights.stat().st_size,
        },
        "classifier": {"use_flash": False, "compile": False, "device": "cpu"},
    }
    return tensors, settings


def export_model(
    family: str,
    pickle_path: Path,
    context_path: Path,
    out: Path,
    tabdpt_weights: Path | None = None,
) -> dict:
    """Write one fitted model as safetensors plus JSON, and return its receipt."""
    import pickle

    with pickle_path.open("rb") as stream:
        model = pickle.load(stream)  # our own fitted file
    with np.load(context_path, allow_pickle=False) as data:
        context = {key: data[key] for key in data.files}
    if family == "realmlp":
        tensors, settings = _realmlp_export(model)
    elif family == "tabm":
        tensors, settings = _tabm_export(model)
    elif family == "tabdpt":
        if tabdpt_weights is None:
            raise ValueError("TabDPT needs the path of its upstream weights")
        tensors, settings = _tabdpt_export(model, context, tabdpt_weights)
    else:
        raise ValueError(f"unknown family {family}")
    out.mkdir(parents=True, exist_ok=False)
    save_file(tensors, str(out / WEIGHTS))
    classes = model.classes_ if hasattr(model, "classes_") else np.unique(context["y"])
    document: dict[str, Any] = {
        "format": FORMAT,
        "family": family,
        "classes": [int(value) for value in classes],
        "features": int(context["x"].shape[1]),
        "converted_from_pickle_sha256": sha256(pickle_path),
    }
    if family == "tabdpt":
        document.update(settings)
    else:
        document["settings"] = settings
    (out / SETTINGS).write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    loaded = load(out, tabdpt_weights)
    reference = np.asarray(model.predict_proba(context["x"]), dtype=np.float64)
    again = np.asarray(loaded.predict_proba(context["x"]), dtype=np.float64)
    return {
        "family": family,
        "pickle_bytes": pickle_path.stat().st_size,
        "pickle_sha256": document["converted_from_pickle_sha256"],
        "safetensors_bytes": (out / WEIGHTS).stat().st_size,
        "safetensors_sha256": sha256(out / WEIGHTS),
        "settings_sha256": sha256(out / SETTINGS),
        "context_rows": len(context["x"]),
        "max_abs_difference_on_context_rows": float(np.abs(reference - again).max()),
        "argmax_flips_on_context_rows": int(
            (reference.argmax(axis=1) != again.argmax(axis=1)).sum()
        ),
    }


def export(args: argparse.Namespace) -> None:
    """Convert every fitted model under `pickles` and write a receipt."""
    receipts = []
    for family in FAMILIES:
        for task in TASKS:
            receipt = export_model(
                family,
                args.pickles / family / task / "estimator.pkl",
                args.context / task / "context.npz",
                args.out / family / task,
                args.tabdpt_weights,
            )
            receipt["task"] = task
            receipts.append(receipt)
            print(json.dumps(receipt), flush=True)
    with (args.out / "export-receipt.json").open("x") as stream:
        json.dump(receipts, stream, indent=2, sort_keys=True)
        stream.write("\n")


# --- verify: predict the frozen panels without pickle, compare, rescore -------


def _compare(new: dict[str, NDArray], stored: dict[str, NDArray]) -> dict[str, dict]:
    """Measure how far new probabilities are from the ones the pickle gave."""
    found = {}
    for task, values in new.items():
        old = stored[task]
        found[task] = {
            "rows": len(values),
            "max_abs_difference": float(np.abs(values - old).max()),
            "argmax_flips": int((values.argmax(axis=1) != old.argmax(axis=1)).sum()),
        }
    return found


def _chain_panel(
    name: str, root: Path, panel: Path, out: Path, weights: Path | None
) -> dict:
    from experiments.foundation_arms import _panel_inputs
    from experiments.transfer import (
        _read_probabilities,
        _validate_predictions,
        score_predictions,
    )

    inputs = _panel_inputs(panel)
    medians = {
        task: np.nanmedian(np.where(np.isfinite(matrix), matrix, np.nan), axis=0)
        for task, matrix in inputs.items()
    }
    new: dict[str, dict[str, NDArray]] = {}
    report: dict[str, Any] = {}
    for family in FAMILIES:
        scores: dict[str, NDArray] = {}
        for task, matrix in inputs.items():
            model = load(root / family / task, weights)
            x = np.where(np.isfinite(matrix), matrix, medians[task])
            scores[task] = np.asarray(model.predict_proba(x), dtype=np.float64)
        _validate_predictions(scores, len(inputs["algorithm_selection"]))
        new[family] = scores
        np.savez_compressed(
            out / f"{name}-{family}.npz",
            algorithm_selection=scores["algorithm_selection"],
            parameter_configuration=scores["parameter_configuration"],
        )
        report[family] = {
            "compared_with_pickle": _compare(
                scores, _read_probabilities(panel / f"{family}.npz")
            )
        }
    rows = json.loads((panel / "oracle.json").read_text())
    predictions = {"fixed": _read_probabilities(panel / "fixed.npz"), **new}
    scored = score_predictions(rows, predictions)
    stored = json.loads((panel / "foundation-metrics.json").read_text())["results"]
    for family in FAMILIES:
        report[family]["chain_f1"] = scored[family]["chain_mean_f1"]
        report[family]["chain_f1_from_pickle"] = stored[family]["chain_mean_f1"]
    return report


def _focus_panel(
    name: str, root: Path, panel: Path, out: Path, weights: Path | None
) -> dict:
    from experiments import lsfm_focus
    from experiments.transfer import _read_probabilities

    description = json.loads((panel / "panel.json").read_text())
    with np.load(panel / "inputs.npz", allow_pickle=False) as data:
        x = data["image_qc"]
    median = np.nanmedian(np.where(np.isfinite(x), x, np.nan), axis=0)
    offsets = np.array(
        [plane["offset_um"] for plane in description["planes"]], dtype=float
    )
    labels = lsfm_focus.labels_at(offsets, description["tolerance_um"])
    stored = json.loads((panel / "foundation-metrics.json").read_text())["scores"][
        "models"
    ]
    report = {}
    for family in FAMILIES:
        model = load(root / family / "image_qc", weights)
        scores = np.asarray(
            model.predict_proba(np.where(np.isfinite(x), x, median)), dtype=np.float64
        )
        scores = scores / np.clip(scores.sum(axis=1, keepdims=True), 1e-9, None)
        np.savez_compressed(out / f"{name}-{family}.npz", image_qc=scores)
        old = _read_probabilities(panel / f"{family}.npz")
        report[family] = {
            "compared_with_pickle": _compare({"image_qc": scores}, old),
            "macro_f1": lsfm_focus.qc_metrics(labels, scores)["macro_f1"],
            "macro_f1_from_pickle": stored[family]["macro_f1"],
        }
    return report


def verify(args: argparse.Namespace) -> None:
    """Predict the frozen panels from the safe files only, and compare."""
    args.out.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {"panels": {}}
    for item in args.panel:
        name, _, location = item.partition("=")
        panel = Path(location)
        kind = _chain_panel if (panel / "oracle.json").exists() else _focus_panel
        report["panels"][name] = kind(
            name, args.safe, panel, args.out, args.tabdpt_weights
        )
    report["pickle_library_imported"] = "pytabkit" in sys.modules
    with (args.out / "verify-receipt.json").open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    worst = max(
        entry["max_abs_difference"]
        for panel in report["panels"].values()
        for family in panel.values()
        for entry in family["compared_with_pickle"].values()
    )
    flips = sum(
        entry["argmax_flips"]
        for panel in report["panels"].values()
        for family in panel.values()
        for entry in family["compared_with_pickle"].values()
    )
    print(
        json.dumps(
            {
                "largest_difference": worst,
                "argmax_flips": flips,
                "pytabkit_imported": report["pickle_library_imported"],
            }
        )
    )


def main() -> None:
    """Run one stage from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    one = sub.add_parser("export")
    one.add_argument("pickles", type=Path)
    one.add_argument("context", type=Path)
    one.add_argument("out", type=Path)
    one.add_argument("--tabdpt-weights", type=Path, required=True)
    two = sub.add_parser("verify")
    two.add_argument("safe", type=Path)
    two.add_argument("out", type=Path)
    two.add_argument("--panel", action="append", required=True, help="NAME=DIR")
    two.add_argument("--tabdpt-weights", type=Path)
    args = parser.parse_args()
    {"export": export, "verify": verify}[args.stage](args)


if __name__ == "__main__":
    main()
