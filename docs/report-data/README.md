# Visual report inputs

`full-results.json.gz` is the frozen input for the Pages homepage. It contains only display tables and previews from the saved pilot and Aitslab transfer runs. `python -m experiments.build_site` renders it with the current report template. The report credits all image sources, including Aitslab-bioimaging1 (CC BY 4.0).

`snapshot.json` and `assets/` are the original pilot viewer inputs. The manifest links the previews to the metrics and test table by SHA-256. The original viewer checks every PNG hash before copying it.

- BBBC039v1: DNA previews and outlines for the held-out, independently annotated U2OS nuclei fields. Model outlines come from reconstructing the recorded algorithm and settings. The exporter checks each reconstructed mask against its frozen instance F1.
- BBBC006v1: Hoechst previews for the held-out wells and focal planes. The exporter matches image IDs, wells and reference labels to the frozen test table. It replays the tabular models and reads saved Kev predictions, then checks the resulting focus metrics against the frozen run.

BBBC039v1 uses CC0. The BBBC006v1 source records a copyright waiver for the images and reference labels. Cite the [BBBC039 dataset](https://bbbc.broadinstitute.org/BBBC039), Caicedo et al. (2019), DOI `10.1002/cyto.a.23863`, and the [BBBC006 dataset](https://bbbc.broadinstitute.org/BBBC006), Ljosa et al. (2012), DOI `10.1038/nmeth.2083`. Model outputs are research results, not new annotations. Built with PriorLabs-TabPFN.

Only display previews and result records belong here. Do not include original TIFFs, source archives, weights, training tables or private paths. See [how to rebuild and publish the visual report](../src/visual-report-build.md).
