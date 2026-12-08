# Build the visual report

The report uses saved results from the held-out pilot. Use the sample controls to compare masks or step through the focal planes of a well. It does not train models or run inference in your browser.

## Preview locally

From the repository root, build into a new directory:

```sh
uv run --locked --group docs poe site docs/_build/preview
```

Open `docs/_build/preview/visual-report/index.html` in a browser. Keep its `assets` folder next to it. To preview over HTTP, serve only the built site:

```sh
uv run --no-sync python -m http.server 8000 --bind 127.0.0.1 --directory docs/_build/preview
```

Open `http://127.0.0.1:8000/visual-report/`. The written results link to the viewer, and the viewer links back to the documentation. No network access, data archives, or model weights are needed to view the report.

## Refresh the frozen snapshot

Keep the original run unchanged. Set `RUN` to the completed run with its models, test table, and metrics. Set `DATA` to the dataset directory in the [benchmark procedure](methodology.md).

```sh
uv sync --locked --extra benchmark
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run --no-sync python \
  -m experiments.visual_evidence "$RUN" "$DATA" docs/_build/next-report-data
```

Review the new `snapshot.json` and PNGs before replacing the files in `docs/report-data`. Keep its README and dataset attributions. Review changes to the written results separately. The exporter checks input hashes, test field identities, regenerated focus metrics, and reconstructed segmentation scores. The browser build checks the snapshot's image hashes. Neither step refits models or changes the benchmark selection.

## Publish on GitHub Pages

The `publish docs` workflow builds and checks the docs and report on pull requests. It deploys only when dispatched from `main`. The workflow does not publish model weights.

1. Review the input snapshot and land the report source and PNGs on `main`.
1. Confirm the intended site visibility before enabling Pages. A private repository does not make its Pages site private. Check [Pages eligibility](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site) and [private-site requirements](https://docs.github.com/en/enterprise-cloud@latest/pages/getting-started-with-github-pages/changing-the-visibility-of-your-github-pages-site). In Settings → Pages, choose GitHub Actions as the source.
1. Run `publish docs` from `main`. Open the linked deployment and follow the Results page to `visual-report/`. Check that a model switch changes the overlay and a plane switch loads a different image.
