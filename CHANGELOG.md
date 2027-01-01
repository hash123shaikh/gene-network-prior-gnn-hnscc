# Changelog

## Website, 2027-01-01

- The website shows one numbered step at a time, with Back and Next buttons, and has the look of the portfolio. Nothing was removed: the filters open with one click, and old links still work.
- Every step of the website explains what you see, how to read it, what was found and what to keep in mind, with the technical words in plain language.

Data, models and results are unchanged.

## v1.1.0 (2026-12-29)

A website and better documentation; analysis code and results unchanged.

- Website (`web/`): choose one of 2,000 genes, swap its network, compare the predictions, explore when a network helps, and
  see which genes the models call important. Made by `scripts/export_web.py`, checked by `tests/test_web.py`.
- README: an opening picture with free medical drawings, credited in `docs/images/drawings/`.
- README: a worked example with one gene, the patient flow, the study workflow, a fuller data section and notes.
- README: states which analyses were added after seeing results and how often the test set was used.
- README: made four sentences more exact: the network swap (at most 0.014 *on average*), the main confidence interval, the
  scatter of the simulations, and what was not tested about genes on top of clinical and pathologic data.

## v1.0.1 (2026-12-24)

Documentation only; code and results unchanged.

- Rewrote the README in plain language: the question, the answer, how the study works, and what it means in practice.
- Added a short README to every folder (`figures/`, `tables/`, `code/`, `data/`, `outputs/`, `scripts/`).
- Updated the figures to their final versions.

## v1.0.0 (2026-12-24)

First public release, accompanying the manuscript in preparation.

- Full pipeline (`run_study.sh`, steps 1–9) from public data to every reported result.
- Models: GCN, GAT, SAGE-style and pooled-readout GNNs; clinical and clinical + pathologic Cox; Cox-LASSO; ridge Cox;
  random survival forest; dense neural network; Laplacian-penalised Cox; edge-product Cox-LASSO.
- Controls: degree-preserving shuffled networks, no network, 50 seeds vs 50 rewirings, graph swap after training.
- Positive controls on TCGA-HNSC and pan-cancer expression (330–6,000 training patients) and the boundary-condition map.
- Figures (`figures/`), result tables (`tables/`, `outputs/`), data download script with checksums, fixed splits.
