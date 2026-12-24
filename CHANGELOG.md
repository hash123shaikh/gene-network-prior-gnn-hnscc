# Changelog

## v1.0.0 (2026-12-24)

First public release, accompanying the manuscript in preparation.

- Full pipeline (`run_study.sh`, steps 1–9) from public data to every reported result.
- Models: GCN, GAT, SAGE-style and pooled-readout GNNs; clinical and clinical + pathologic Cox; Cox-LASSO; ridge Cox;
  random survival forest; dense neural network; Laplacian-penalised Cox; edge-product Cox-LASSO.
- Controls: degree-preserving shuffled networks, no network, 50 seeds vs 50 rewirings, graph swap after training.
- Positive controls on TCGA-HNSC and pan-cancer expression (330–6,000 training patients) and the boundary-condition map.
- Figures (`figures/`), result tables (`tables/`, `outputs/`), data download script with checksums, fixed splits.
