"""
CLI for morphcerna
"""

import json
from pathlib import Path

import fire

from morphcerna.decisions import Recommender
from morphcerna.main import show_message
from morphcerna.models import FAMILIES
from morphcerna.schemas import TASKS


def _selected_paths(selection: Path) -> dict[str, Path]:
    families = json.loads(selection.read_text())
    if not isinstance(families, dict) or families.keys() != set(TASKS):
        raise ValueError(
            "selection must name one model family for each of the three tasks"
        )
    for task in TASKS:
        if families[task] not in FAMILIES:
            raise ValueError(
                f"unsupported model family for {task}: {families[task]!r}; "
                "Kev predictions use the separate experiment environment"
            )
    return {task: selection.parent / "models" / families[task] / task for task in TASKS}


class morphcernaCLI:
    def evaluate(
        self,
        *images: str,
        models: str | None = None,
        selection: str | None = None,
        checkpoint: str | None = None,
        min_confidence: float = 0.5,
    ) -> None:
        """Print one recommendation bundle per TIFF; --selection loads a frozen run."""
        if not images:
            raise ValueError("supply at least one DNA TIFF image")
        if models is not None and selection is not None:
            raise ValueError("use either --models or --selection, not both")
        recommender = Recommender(
            _selected_paths(Path(selection)) if selection is not None else models,
            checkpoint=Path(checkpoint) if checkpoint else None,
            min_confidence=min_confidence,
        )
        for result in recommender.batch(images):
            print(json.dumps(result, allow_nan=False))

    def show_message(
        self,
        message: str = "Hello, world!",
    ) -> None:
        """
        CLI interface for show_message.

        Args:
            message (str):
                The message to print.
                Defaults to 'Hello, world!'.

        """
        print(show_message(message=message))


def trigger() -> None:
    """
    Trigger the CLI to run.
    """
    fire.Fire(morphcernaCLI)
