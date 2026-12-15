# morphcerna

Local decision models for microscopy: check technical focus, rank two nuclei segmentation methods, and recommend bounded parameters. A recommendation never runs segmentation or changes an experiment.

```sh
uv sync --locked
uv run --locked morphcerna evaluate path/to/dna-plane.tif
```

The default is an unscored demonstration. It asks for manual focus review and gives a fixed segmentation starting point. The command accepts multiple DNA TIFFs and writes one JSON object per image.

Install the `benchmark` extra to load fitted models. Pass `--models "$RUN/models/lightgbm"` to use one family, or `--selection "$RUN/selection.json"` to use the tabular models chosen on validation. If you use TabPFN, also pass `--checkpoint` with the pinned weights and place the SHA-256 sidecar next to them.

```python
from morphcerna import evaluate_image

result = evaluate_image("path/to/dna-plane.tif", models="path/to/run/models/lightgbm")
```

## Results report

[Build the results homepage](docs/src/visual-report-build.md) to see the sortable leaderboard, the three task scores, and side-by-side image comparisons. This is the page prepared for GitHub Pages. It needs no model downloads.

See [the held-out results](docs/src/results.md), [data and split provenance](docs/src/datasets.md), [the reproduction procedure](docs/src/methodology.md), and [model artifacts](docs/src/models.md). This is a small research benchmark, not a production QC system or a hosted service.
