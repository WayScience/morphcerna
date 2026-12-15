"""Fine-tune the shipped Nimble 9B v3 on pilot algorithm-selection rows.

Starts from the merged shipped weights and adds one new LoRA adapter, using the
repository's own prompt compiler, candidate cross-entropy loss and LoRA recipe.
Fit on the pilot train rows, choose the learning rate and epoch on the pilot
validation rows, then freeze. Run inside the Nimble serving environment:

    python -m experiments.nimble_finetune train --merged M --data D --out O
    python -m experiments.nimble_finetune merge --merged M --adapter A --out O
"""

import argparse
import hashlib
import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import peft  # ty: ignore[import-not-found]
import torch
import transformers  # ty: ignore[import-not-found]
from nimble.evaluation import evaluate_pilot  # ty: ignore[import-not-found]
from nimble.training import schema_data, schema_train  # ty: ignore[import-not-found]
from torch.optim.lr_scheduler import LambdaLR

from experiments.nimble_prompt import CHOICES, FOCUS_CHOICES, focus_request, request
from experiments.nimble_schedule import choose_best, lr_factor

SEED = 17
MAX_LENGTH = 2048
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
    "schema_config.json",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


QUESTION = {
    "algorithm_selection": (request, CHOICES),
    "image_qc": (focus_request, FOCUS_CHOICES),
}


def build_rows(
    path: Path,
    split: str,
    tokenizer: object,
    shuffle: int | None,
    task: str = "algorithm_selection",
) -> list:
    """Tokenize one split. Training shuffles choice order; validation does not."""
    build, choices = QUESTION[task]
    data = np.load(path, allow_pickle=False)
    rows = []
    for i, (values, label, group) in enumerate(
        zip(data["x"], data["y"], data["groups"], strict=True)
    ):
        context, schema = evaluate_pilot.adapt_input(build(values.tolist()))
        raw = {
            "id": f"{split}-{i:03d}",
            "group_id": str(group),
            "source_family": str(group),
            "context": context,
            "schema": schema,
            "field": "decision",
            "target": choices[int(label)],
        }
        encoded = schema_data.encode_scoring(raw, tokenizer, MAX_LENGTH, shuffle)
        rows.append(
            {
                "input_ids": encoded["prompt_token_ids"],
                "candidate_ids": encoded["candidate_token_ids"],
                "labels": encoded["target_index"],
                "id": raw["id"],
            }
        )
    return rows


def _to_cuda(batch: dict) -> dict:
    return {key: value.cuda() for key, value in batch.items()}


@torch.no_grad()
def evaluate(
    model: torch.nn.Module, rows: list, collator: schema_train.CandidateCollator
) -> dict:
    """Mean NLL, Brier score and accuracy over the candidate choices."""
    model.eval()
    nll = brier = correct = 0.0
    for row in rows:
        batch = _to_cuda(collator([row]))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = schema_train.candidate_logits(model, batch)[0]
        count = len(row["candidate_ids"])
        probabilities = logits[:count].softmax(-1)
        gold = row["labels"]
        onehot = torch.zeros(count, device=probabilities.device)
        onehot[gold] = 1
        nll += -math.log(max(probabilities[gold].item(), 1e-12))
        brier += ((probabilities - onehot) ** 2).sum().item()
        correct += float(probabilities.argmax().item() == gold)
    return {
        "val_nll": nll / len(rows),
        "val_brier": brier / len(rows),
        "val_accuracy": correct / len(rows),
    }


class Data(NamedTuple):
    """Tokenized rows and the batch collator for one fine-tune."""

    train: list
    validation: list
    collator: schema_train.CandidateCollator


def train_one(
    base: torch.nn.Module,
    lr: float,
    data: Data,
    args: argparse.Namespace,
    best: dict,
) -> list:
    """Train one learning rate for all epochs; keep the best adapter so far."""
    train, validation, collator = data
    torch.manual_seed(SEED)
    targets = [
        name
        for name, layer in base.named_modules()
        if isinstance(layer, torch.nn.Linear) and ".language_model." in name
    ]
    if not targets:
        raise RuntimeError("no language-model linear layers matched")
    config = peft.LoraConfig(
        r=args.rank,
        lora_alpha=2 * args.rank,
        lora_dropout=0.05,
        target_modules=targets,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = peft.get_peft_model(base, config)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    per_step = args.batch_size * args.accumulation
    steps_per_epoch = math.ceil(len(train) / per_step)
    total = steps_per_epoch * args.epochs
    warmup = max(1, round(0.1 * total))
    scheduler = LambdaLR(optimizer, lambda s: lr_factor(s, warmup, total))
    order_rng = random.Random(f"{SEED}:{lr}")
    history = [
        {
            "lr": lr,
            "epoch": 0,
            "train_nll": None,
            **evaluate(model, validation, collator),
        }
    ]
    print(json.dumps(history[0]), flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(train)))
        order_rng.shuffle(order)
        loss_sum = 0.0
        for start in range(0, len(order), per_step):
            chunk = order[start : start + per_step]
            optimizer.zero_grad(set_to_none=True)
            for micro in range(0, len(chunk), args.batch_size):
                rows = [train[i] for i in chunk[micro : micro + args.batch_size]]
                batch = _to_cuda(collator(rows))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = schema_train.candidate_logits(model, batch)
                loss = torch.nn.functional.cross_entropy(
                    logits, batch["labels"], reduction="sum"
                )
                if not torch.isfinite(loss):
                    finite = torch.isfinite(logits[batch["candidate_mask"]]).all()
                    shape = tuple(batch["input_ids"].shape)
                    raise FloatingPointError(
                        "non-finite training loss: candidate logits finite="
                        f"{bool(finite)}, batch shape={shape}, "
                        f"ids={[r['id'] for r in rows]}"
                    )
                (loss / len(chunk)).backward()
                loss_sum += loss.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
        record = {
            "lr": lr,
            "epoch": epoch,
            "train_nll": loss_sum / len(train),
            **evaluate(model, validation, collator),
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        if choose_best([record, *best["rows"]]) is record:
            model.save_pretrained(args.out / "best-adapter")
        best["rows"].append(record)
    model.unload()
    del optimizer, scheduler, model
    torch.cuda.empty_cache()
    return history


def train(args: argparse.Namespace) -> None:
    """Run the learning-rate and epoch grid and keep the best adapter."""
    args.out.mkdir(parents=True)
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.merged)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_rows = build_rows(
        args.data / "train.npz", "train", tokenizer, SEED, args.task
    )
    validation_rows = build_rows(
        args.data / "validation.npz", "validation", tokenizer, None, args.task
    )
    collator = schema_train.CandidateCollator(tokenizer.pad_token_id)
    base = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
        args.merged, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")
    base.config.use_cache = False
    started = time.monotonic()
    best: dict = {"rows": []}
    history: list = []
    for lr in args.lrs:
        history += train_one(
            base, lr, Data(train_rows, validation_rows, collator), args, best
        )
        history_path = args.out / "history.json"
        history_path.write_text(json.dumps(history, indent=2) + "\n")
    selected = choose_best(history)
    (args.out / "selection.json").write_text(
        json.dumps(
            {
                "criterion": (
                    "lowest validation NLL; ties by Brier, fewer epochs, lower rate"
                ),
                "selected": selected,
                "test_split_used": False,
                "external_panels_used": False,
            },
            indent=2,
        )
        + "\n"
    )
    config = {
        "start": "shipped Bespoke-Nimble-9B-v3 (merged)",
        "task": args.task,
        "seed": SEED,
        "lora_rank": args.rank,
        "batch_size": args.batch_size,
        "accumulation": args.accumulation,
        "epochs": args.epochs,
        "learning_rates": args.lrs,
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "train_npz_sha256": _sha256(args.data / "train.npz"),
        "validation_npz_sha256": _sha256(args.data / "validation.npz"),
        "versions": {
            "torch": torch.__version__,
            "peft": peft.__version__,
            "transformers": transformers.__version__,
        },
        "gpu": torch.cuda.get_device_name(),
        "wall_seconds": time.monotonic() - started,
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps({"selected": selected}), flush=True)


def merge(args: argparse.Namespace) -> None:
    """Fold the selected adapter into a copy of the shipped merged weights."""
    args.out.mkdir(parents=True)
    base = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
        args.merged, dtype=torch.bfloat16
    ).to("cuda")
    merged = peft.PeftModel.from_pretrained(base, args.adapter).merge_and_unload(
        safe_merge=True
    )
    merged.save_pretrained(args.out)
    for name in TOKENIZER_FILES:
        shutil.copy2(args.merged / name, args.out / name)
    ready = {
        "start": json.loads((args.merged / "READY.json").read_text()),
        "finetune_adapter_sha256": _sha256(args.adapter / "adapter_model.safetensors"),
        "selection": json.loads((args.adapter.parent / "selection.json").read_text()),
    }
    (args.out / "READY.json").write_text(json.dumps(ready, indent=2) + "\n")
    print(f"merged to {args.out}", flush=True)


def main() -> None:
    """Parse the command line and run one stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("--merged", type=Path, required=True)
    fit.add_argument("--data", type=Path, required=True)
    fit.add_argument("--out", type=Path, required=True)
    fit.add_argument("--task", choices=tuple(QUESTION), default="algorithm_selection")
    fit.add_argument("--lrs", type=float, nargs="+", default=[1e-5, 2e-5, 5e-5])
    fit.add_argument("--epochs", type=int, default=3)
    # The repository's trainer also uses one row per forward pass: padded
    # batches are fragile in this model's linear-attention layers.
    fit.add_argument("--batch-size", type=int, default=1)
    fit.add_argument("--accumulation", type=int, default=8)
    fit.add_argument("--rank", type=int, default=16)
    fold = sub.add_parser("merge")
    fold.add_argument("--merged", type=Path, required=True)
    fold.add_argument("--adapter", type=Path, required=True)
    fold.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    {"train": train, "merge": merge}[args.command](args)


if __name__ == "__main__":
    main()
