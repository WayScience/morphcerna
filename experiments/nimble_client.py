"""Ask a running Nimble server for one decision per frozen panel field.

Run inside the Nimble serving environment. The request carries only the 11
frozen measurements and the fixed two-choice question: no labels, masks,
identifiers or split fields.
"""

import argparse
import json
import time
from pathlib import Path

import httpx  # ty: ignore[import-not-found]
import numpy as np

from experiments.nimble_prompt import focus_request, request


def score(args: argparse.Namespace) -> None:
    """Score every field in the panel inputs and write the raw answers."""
    with np.load(args.inputs, allow_pickle=False) as data:
        rows = data[args.task]
    build = {"algorithm_selection": request, "image_qc": focus_request}[args.task]
    answers = {}
    with httpx.Client(timeout=180) as client:
        if client.get(f"{args.url}/health").status_code != httpx.codes.OK:
            raise RuntimeError("server is not healthy")
        for index, row in enumerate(rows):
            payload = {"model": "nimble-latest", **build(row.tolist())}
            started = time.monotonic()
            response = client.post(f"{args.url}/v1/systemone", json=payload)
            response.raise_for_status()
            answers[str(index)] = {
                "row": index,
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "response": response.json(),
            }
    with args.out.open("x") as stream:
        json.dump(
            {
                "baseline": args.label,
                "model_revision": json.loads(args.ready.read_text()),
                "task": args.task,
                "prompt": {
                    "algorithm_selection": (
                        "two real algorithm choices (components, watershed)"
                    ),
                    "image_qc": "two focus choices (in-focus, out-of-focus)",
                }[args.task],
                "state_format": "named measurement list from the frozen 11 features",
                "requests": answers,
            },
            stream,
            indent=2,
        )
    print(f"scored {len(answers)} fields -> {args.out}", flush=True)


def main() -> None:
    """Parse the command line and score one panel."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--task",
        choices=("algorithm_selection", "image_qc"),
        default="algorithm_selection",
    )
    score(parser.parse_args())


if __name__ == "__main__":
    main()
