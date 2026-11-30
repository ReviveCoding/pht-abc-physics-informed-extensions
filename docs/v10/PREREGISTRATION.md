# v10 Standard Baseline Benchmark Preregistration

## Frozen history
All v1-v9 source, results, failures, and claim boundaries remain unchanged. The v9 reference values are recorded in `benchmarks/v10/registry/frozen_v9_metrics.json`.

## Comparison hierarchy
Sanity baseline -> standard baseline -> strong internal baseline -> proposed end-to-end method -> oracle reference.

## Primary synthetic comparisons
- PHT: tri-residual ID-only versus XGBoost, vanilla LSTM, GRU, PHT-style two-stage proxy, hard router, and tri-regime.
- ABC: range/bias switch versus raw box, fixed margins, WBF, ID-only residual GBR, ABC, geometry residual, and global fusion.
- PDE: warm-QoI versus cold-QoI under identical tolerance.
- UQ: rank-cost versus random, cheapest-first, largest-deficit, and shortest-effort.

## Claim boundaries
This benchmark is synthetic. `pht_proxy_lstm` is not the published PHT implementation. The declared-shift-assisted PHT and ABC corrections are reported separately and are not the primary fair OOD comparisons.
