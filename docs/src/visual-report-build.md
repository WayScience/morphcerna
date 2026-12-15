# Build the visual report

## Preview the Pages homepage

This report combines the pilot and independent test. It shows matching image crops and whole fields side by side. Each model has its own outline color.

```sh
python3 -m experiments.build_site docs/_build/pages-preview
```

Open `docs/_build/pages-preview/index.html`. It is the same homepage that Pages serves. It contains the sortable scores and all image previews, with no server, data archives, or model weights needed. Build into a new directory.

## Refresh the full results snapshot

```sh
uv run --frozen python -m experiments.full_results runs "$DATA" "$ARCHIVE" \
  docs/_build/full-results.json.gz
```

Use the saved CoreWeave, original Kev pointer and Aitslab runs. Set `DATA` to the directory with `bbbc006` and `bbbc039`. Set `ARCHIVE` to the pinned Aitslab `test_nuclei.zip` file. Build with `--snapshot docs/_build/full-results.json.gz` and review the result before replacing `docs/report-data/full-results.json.gz`.

## Original pilot viewer

The report uses saved results from the held-out pilot. Use the sample controls to compare masks or step through the focal planes of a well. It does not train models or run inference in your browser.

## Preview locally

From the repository root, build into a new directory:

```sh
python3 -m experiments.visual_report docs/report-data docs/_build/pilot-preview
```

Open `docs/_build/pilot-preview/index.html` in a browser. Keep its `assets` folder next to it. This viewer is not part of the Pages artifact.

## Refresh the frozen snapshot

Keep the original run unchanged. Set `RUN` to the completed run with its models, test table, and metrics. Set `DATA` to the dataset directory in the [benchmark procedure](methodology.md).

```sh
uv sync --locked --extra benchmark
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run --no-sync python \
  -m experiments.visual_evidence "$RUN" "$DATA" docs/_build/next-report-data
```

Review the new `snapshot.json` and PNGs before replacing the files in `docs/report-data`. Keep its README and dataset attributions. Review changes to the written results separately. The exporter checks input hashes, test field identities, regenerated focus metrics, and reconstructed segmentation scores. The browser build checks the snapshot's image hashes. Neither step refits models or changes the benchmark selection.

## Publish on GitHub Pages

The `publish results` workflow builds the homepage on pull requests. It deploys from `main`: automatically when the report data, template or build script changes, and on demand with `gh workflow run publish-docs.yml --ref main`. The Pages artifact contains one page, not the source docs, datasets, or model weights.

1. Review and land the report source and `docs/report-data/full-results.json.gz` on `main`.
1. Confirm the intended site visibility before enabling Pages. A private repository does not make its Pages site private. Check [Pages eligibility](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site) and [private-site requirements](https://docs.github.com/en/enterprise-cloud@latest/pages/getting-started-with-github-pages/changing-the-visibility-of-your-github-pages-site). In Settings → Pages, choose GitHub Actions as the source.
1. Push to `main`, or run `publish results` from `main` (`gh workflow run publish-docs.yml --ref main`). Open the deployment URL directly. Check that it shows the report, that sorting changes row order, and that the side-by-side outlines load. Use that verified URL as the repository website link.

## The plots and the total score

The page draws its plots as plain SVG with `experiments/plots.js`. The script has no library and works offline. There are eight plots: for each of the overall, focus, algorithm and configuration scores, one against storage and one against peak memory. The saved snapshot holds only the plot's data (`plot_data`). The script is added when the site is built.

The total score column of the summary table is half the pilot three-task score, a quarter storage credit and a quarter memory credit. A credit is 1 for the smallest size and 0 for the largest, on a log scale. The weights are `TOTAL_WEIGHTS` in `experiments/full_results.py`. The credits compare only the models in the table.
