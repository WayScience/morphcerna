"""Bounded CPU fine-tune of a Kev-initialized shared backbone and three new heads.

Run in the separate Kev environment: TabPFN 2.1 needs huggingface-hub <1,
whereas this Transformers release needs Hugging Face Hub >=1.
"""

import argparse
import hashlib
import json
import platform
import resource
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from numpy.lib.npyio import NpzFile
from peft import PeftModel  # ty: ignore[import-not-found]
from safetensors.torch import load_file, save_file  # ty: ignore[import-not-found]
from torch import nn
from torch.nn import functional
from transformers import (  # ty: ignore[import-not-found]
    AutoModelForCausalLM,
    AutoTokenizer,
)

if __package__:
    from experiments.kev_audit import train_adapter_tensor
else:
    from kev_audit import train_adapter_tensor

TASKS = {"image_qc": 2, "algorithm_selection": 2, "parameter_configuration": 6}
SEED = 237
TRAIN_BATCH = 12
BASE_REVISION = "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"
ADAPTER_REVISION = "9a45d25eb2ab761841196625383fa1dff0e56c1e"
BASE_SHARD = "model.safetensors-00001-of-00001.safetensors"
BASE_SHA256 = "c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c"
ADAPTER_SHA256 = "9b908623acb162118575f4e7a94524f9c139c335be4bfb74d6cfceca01e1885a"


def _digest(file: Path) -> str:
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _state(rows: np.ndarray) -> list[str]:
    """Serialize only the common ordered measurements and optional algorithm ID."""
    return [
        ",".join(f"{v:.5g}" if np.isfinite(v) else "missing" for v in row)
        for row in rows
    ]


class KevThreeHeads(nn.Module):
    """Load actual Kev LoRA in feature-extraction mode; replace its pointer head."""

    def __init__(self, base: Path, adapter: Path, mode: str = "finetune") -> None:
        super().__init__()
        self.mode = mode
        if _digest(base / BASE_SHARD) != BASE_SHA256:
            raise ValueError("Kev base SHA-256 mismatch")
        if _digest(adapter / "adapter_model.safetensors") != ADAPTER_SHA256:
            raise ValueError("Kev adapter SHA-256 mismatch")
        self.tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
        backbone = AutoModelForCausalLM.from_pretrained(
            base,
            local_files_only=True,
            dtype=torch.float32,
            attn_implementation="eager",
        ).model
        self.backbone = PeftModel.from_pretrained(backbone, adapter, is_trainable=True)
        for name, param in self.backbone.named_parameters():
            param.requires_grad_(train_adapter_tensor(name, mode))
        if mode == "finetune" and not any(
            p.requires_grad for p in self.backbone.parameters()
        ):
            raise ValueError("no pretrained adapter tensors matched the final layer")
        width = int(backbone.config.hidden_size)
        self.heads = nn.ModuleDict(
            {
                key: nn.Sequential(nn.LayerNorm(width), nn.Linear(width, n))
                for key, n in TASKS.items()
            }
        )

    def forward(self, x: np.ndarray, task: str) -> torch.Tensor:
        """Pool the final non-padding token without generation or mask input."""
        encoding = self.tokenizer(_state(x), padding=True, return_tensors="pt")
        hidden = self.backbone(**encoding, use_cache=False).last_hidden_state
        keep = encoding["attention_mask"].bool()
        positions = (
            torch.arange(keep.shape[1])
            .expand_as(keep)
            .masked_fill(~keep, -1)
            .max(dim=1)
            .values
        )
        pooled = hidden[torch.arange(len(x)), positions].float()
        return self.heads[task](pooled)

    def trained_state(self) -> dict[str, torch.Tensor]:
        """Do not duplicate untouched base or upstream adapter weights."""
        return {
            n: p.detach().clone().contiguous()
            for n, p in self.named_parameters()
            if p.requires_grad
        }

    def reload(self, path: Path) -> None:
        """Restore only allowed fine-tuned adapter tensors and heads."""
        state = load_file(path, device="cpu")
        if set(state) != set(self.trained_state()):
            raise ValueError("Kev artifact has unexpected trainable tensor keys")
        self.load_state_dict(state, strict=False)


@torch.no_grad()
def _logits(model: KevThreeHeads, x: np.ndarray, key: str) -> torch.Tensor:
    model.eval()
    return torch.cat(
        [model(x[i : i + TRAIN_BATCH], key) for i in range(0, len(x), TRAIN_BATCH)]
    )


def _fit(model: KevThreeHeads, train: NpzFile, val: NpzFile, output: Path) -> None:
    model.eval()  # Disable inherited adapter dropout for deterministic small CPU fits.
    initial = model.trained_state()
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [p for p in model.backbone.parameters() if p.requires_grad],
                "lr": 0.0001,
            },
            {"params": model.heads.parameters(), "lr": 0.001},
        ]
    )
    rng = np.random.default_rng(SEED)
    orders = {k: rng.permutation(len(train[k])) for k in TASKS}
    losses = []
    start = perf_counter()
    for pos in range(0, max(map(len, orders.values())), TRAIN_BATCH):
        optimizer.zero_grad(set_to_none=True)
        values = {}
        active = sum(pos < len(order) for order in orders.values())
        for key, order in orders.items():
            idx = order[pos : pos + TRAIN_BATCH]
            if len(idx):
                result = model(train[key][idx], key)
                loss = functional.cross_entropy(
                    result, torch.from_numpy(train[f"{key}_y"][idx])
                )
                (loss / active).backward()
                values[key] = float(loss.detach())
        optimizer.step()
        losses.append(values)
        print(f"Step {len(losses)}: {values}", flush=True)
    updated = [
        k for k, v in model.trained_state().items() if not torch.equal(initial[k], v)
    ]
    if model.mode == "finetune" and not any(k.startswith("backbone.") for k in updated):
        raise RuntimeError("no pretrained LoRA tensor changed")
    if any(not any(n.startswith(f"heads.{task}.") for n in updated) for task in TASKS):
        raise RuntimeError("at least one task head did not update")
    output.mkdir()
    weights = output / "three-heads.safetensors"
    save_file(model.trained_state(), weights)
    model.reload(weights)
    validation = {k: _logits(model, val[k], k) for k in TASKS}
    temperatures = {}
    for key, values in validation.items():
        labels = torch.from_numpy(val[f"{key}_y"])
        temperatures[key] = min(
            (1.0, 0.5, 0.75, 1.5, 2.0, 3.0, 5.0),
            key=lambda t: float(functional.cross_entropy(values / t, labels)),
        )
    receipt = {
        "base_revision": BASE_REVISION,
        "adapter_revision": ADAPTER_REVISION,
        "base_sha256": BASE_SHA256,
        "adapter_sha256": ADAPTER_SHA256,
        "weights_sha256": _digest(weights),
        "mode": model.mode,
        "changed_tensor_names": sorted(updated),
        "optimizer": {"type": "AdamW", "adapter_lr": 0.0001, "head_lr": 0.001},
        "seed": SEED,
        "training_rows": {k: len(train[k]) for k in TASKS},
        "batch_size": TRAIN_BATCH,
        "epochs": 1,
        "train_loss_by_step": losses,
        "validation_loss": {
            k: float(
                functional.cross_entropy(validation[k], torch.from_numpy(val[f"{k}_y"]))
            )
            for k in TASKS
        },
        "temperature": temperatures,
        "cpu_threads": torch.get_num_threads(),
        "wall_seconds": perf_counter() - start,
    }
    (output / "receipt.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    )


def _predict(
    model: KevThreeHeads,
    inputs: NpzFile,
    artifact: Path,
    output: Path,
    *,
    load_seconds: float,
) -> None:
    reload_start = perf_counter()
    receipt = json.loads((artifact / "receipt.json").read_text())
    weights = artifact / "three-heads.safetensors"
    if _digest(weights) != receipt["weights_sha256"]:
        raise ValueError("fine-tuned Kev weights SHA-256 mismatch")
    model.reload(weights)
    load_seconds += perf_counter() - reload_start
    timings, outputs = {}, {}
    requested = set(inputs.files) & TASKS.keys()
    if not requested or any(not len(inputs[key]) for key in requested):
        raise ValueError("Kev needs at least one nonempty task input")
    for key in (task for task in TASKS if task in requested):
        threshold = receipt["temperature"][key]
        start = perf_counter()
        values = _logits(model, inputs[key], key)
        batch_seconds = perf_counter() - start
        _logits(model, inputs[key][:1], key)
        samples = []
        for i in range(min(7, len(inputs[key]))):
            start = perf_counter()
            _logits(model, inputs[key][i : i + 1], key)
            samples.append(perf_counter() - start)
        outputs[key] = torch.softmax(values / threshold, dim=1).numpy()
        timings[key] = {
            "batch_seconds": batch_seconds,
            "batch_rows": len(values),
            "warm_samples_seconds": samples,
        }
    with output.open("xb") as stream:
        np.savez_compressed(stream, **outputs)
    scale = 1 if platform.system() == "Darwin" else 1024
    (output.with_suffix(".timing.json")).write_text(
        json.dumps(
            {
                "tasks": timings,
                "load_seconds": load_seconds,
                "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                * scale,
            },
            indent=2,
        )
        + "\n"
    )


def main() -> None:
    """Fit or run clean-process CPU prediction against a pinned checkpoint."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "predict"))
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--val", type=Path)
    p.add_argument("--artifact", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--mode", choices=("finetune", "heads-only"), default="finetune")
    args = p.parse_args()
    if (args.stage == "fit" and args.val is None) or (
        args.stage == "predict" and args.out is None
    ):
        p.error("fit requires --val and predict requires --out")
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    load_start = perf_counter()
    mode = args.mode
    if args.stage == "predict":
        mode = json.loads((args.artifact / "receipt.json").read_text()).get(
            "mode", "finetune"
        )
    if mode not in ("finetune", "heads-only"):
        p.error("invalid Kev artifact mode")
    model = KevThreeHeads(args.base, args.adapter, mode)
    load_seconds = perf_counter() - load_start
    with np.load(args.input, allow_pickle=False) as inputs:
        if args.stage == "fit":
            with np.load(args.val, allow_pickle=False) as val:
                _fit(model, inputs, val, args.artifact)
        else:
            _predict(model, inputs, args.artifact, args.out, load_seconds=load_seconds)


if __name__ == "__main__":
    main()
