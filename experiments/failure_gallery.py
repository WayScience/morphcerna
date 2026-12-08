"""Render a local review gallery for the highest-regret locked test fields."""

import argparse
import csv
import html
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.segmentation import find_boundaries

from morphcerna.datasets import bbbc039
from morphcerna.segmentation import GRID, instance_f1, segment


def _pane(
    image: np.ndarray, labels: np.ndarray, color: tuple[int, int, int]
) -> np.ndarray:
    """Render one boundary overlay without modifying analysis pixels."""
    rgb = np.repeat(image[:, :, None], 3, axis=2)
    rgb[find_boundaries(labels, mode="inner")] = color
    return rgb


def main() -> None:
    """Use the recorded recommendation, and verify its score before rendering."""
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("segmentation", type=Path)
    args.add_argument("run", type=Path)
    options = args.parse_args()
    with (options.run / "failure-cases.csv").open(newline="") as stream:
        rows = {r["image_id"]: r for r in csv.DictReader(stream)}
    output = options.run / "failure-gallery"
    output.mkdir()
    figures = {}
    for field in bbbc039(options.segmentation, "test"):
        if (row := rows.get(field.image_id)) is None or field.mask is None:
            continue
        alg = row["algorithm"]
        config = GRID[alg][int(row["configuration_index"])]
        predicted = segment(field.pixels, alg, config)
        if not np.isclose(
            instance_f1(field.mask, predicted), float(row["instance_f1"])
        ):
            raise ValueError(
                f"gallery score does not match benchmark: {field.image_id}"
            )
        low, high = np.quantile(field.pixels, [0.01, 0.99])
        gray = np.asarray(
            255 * np.clip((field.pixels - low) / max(high - low, 1), 0, 1),
            dtype=np.uint8,
        )
        panes = np.concatenate(
            (
                np.repeat(gray[:, :, None], 3, axis=2),
                _pane(gray, field.mask, (38, 220, 145)),
                _pane(gray, predicted, (255, 148, 75)),
            ),
            axis=1,
        )
        file = f"{field.image_id}.png"
        Image.fromarray(panes).save(output / file)
        caption = (
            f"{field.image_id}: {alg}, {config}; "
            f"instance F1 {float(row['instance_f1']):.3f}, "
            f"oracle {float(row['oracle_f1']):.3f}, regret {float(row['regret']):.3f}"
        )
        figures[field.image_id] = (
            f'<figure><img loading="lazy" width="100%" src="{html.escape(file)}" '
            f'alt="{html.escape(caption)}"><figcaption>{html.escape(caption)}</figcaption></figure>'
        )
    if set(figures) != set(rows):
        raise ValueError("gallery is missing requested test fields")
    (output / "index.html").write_text(
        "<!doctype html><meta charset=utf-8><title>morphcerna failures</title>"
        "<h1>Largest segmentation regret</h1><p>Left: DNA. "
        "Center: independent reference (green). Right: selected prediction (orange). "
        "Display limits: per-field 1st to 99th percentiles.</p>"
        + "\n".join(figures[i] for i in rows)
    )
    print(
        f"Read back benchmark scores for {len(figures)} PNGs: {output / 'index.html'}"
    )


if __name__ == "__main__":
    main()
