"""Prove a saved Kev update differs from the pinned pretrained adapter."""

import argparse
import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


def train_adapter_tensor(name: str, mode: str) -> bool:
    """Update only final-layer LoRA in the fine-tuned arm."""
    return mode == "finetune" and ".layers.23." in name and ".lora_" in name


def compare_adapter(
    upstream: Mapping[str, NDArray], trained: Mapping[str, NDArray]
) -> dict[str, dict]:
    """Map PEFT names and measure actual differences, not only key presence."""
    expected = {
        "backbone." + name.removesuffix(".weight") + ".default.weight": value
        for name, value in upstream.items()
        if ".layers.23." in name and ".lora_" in name and name.endswith(".weight")
    }
    actual = {
        name: value for name, value in trained.items() if name.startswith("backbone.")
    }
    if not actual or actual.keys() != expected.keys():
        raise ValueError("missing or unexpected adapter tensors")
    report = {}
    for name, after in actual.items():
        before = expected[name]
        if before.shape != after.shape or not np.isfinite(after).all():
            raise ValueError(f"invalid adapter tensor: {name}")
        delta = after.astype(np.float64) - before.astype(np.float64)
        report[name] = {
            "shape": list(after.shape),
            "changed_elements": int(np.count_nonzero(delta)),
            "max_absolute_delta": float(np.max(np.abs(delta))),
        }
    if not any(row["changed_elements"] for row in report.values()):
        raise ValueError("no adapter tensor changed")
    return report


def main() -> None:
    """Hash the inputs, verify all heads, and save a tensor-level audit."""
    from safetensors.numpy import load_file  # ty: ignore[import-not-found]

    from experiments.kev import ADAPTER_SHA256, TASKS, _digest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter_weights", type=Path)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    weights = args.artifact / "three-heads.safetensors"
    receipt = json.loads((args.artifact / "receipt.json").read_text())
    if (
        _digest(args.adapter_weights) != ADAPTER_SHA256
        or _digest(weights) != receipt["weights_sha256"]
    ):
        raise ValueError("weights do not match the pinned digests")
    trained = load_file(weights)
    heads = {}
    for task, classes in TASKS.items():
        prefix = f"heads.{task}."
        tensors = {
            k.removeprefix(prefix): v
            for k, v in trained.items()
            if k.startswith(prefix)
        }
        if set(tensors) != {"0.weight", "0.bias", "1.weight", "1.bias"}:
            raise ValueError(f"incomplete head: {task}")
        if tensors["1.weight"].shape[0] != classes or tensors["1.bias"].shape != (
            classes,
        ):
            raise ValueError(f"incorrect head size: {task}")
        heads[task] = {k: list(v.shape) for k, v in tensors.items()}
    with args.output.open("x") as stream:
        json.dump(
            {
                "upstream_sha256": ADAPTER_SHA256,
                "trained_sha256": receipt["weights_sha256"],
                "adapter": compare_adapter(load_file(args.adapter_weights), trained),
                "heads": heads,
            },
            stream,
            indent=2,
            allow_nan=False,
        )


if __name__ == "__main__":
    main()
