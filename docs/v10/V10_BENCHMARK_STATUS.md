# v10 Standard Baseline Benchmark Status

## Completion

The synthetic v10 benchmark is complete on disjoint training, development, calibration, and ten-seed confirmation pools.

- 219 cumulative tests passed across v1-v10.
- PDE QoI bound violations: 0.
- PDE uncertified stops: 0.
- PDE linear-solver fallbacks: 0.
- UQ contract violations: 0.
- Harmful or expired operational commits: 0.

## Main findings

### PHT

- The strongest generic sequence baseline was GRU with macro RMSE 4.1077.
- The deterministic tri-regime physics baseline reached macro RMSE 2.7730.
- The primary ID-only tri-regime residual correction reached 2.8056 and did not improve tri-regime.
- A declared-shift-assisted correction reached 2.4248, but it is a diagnostic reference rather than a fair unknown-shift comparison.
- Standard models were stronger in the high-noise regime, while physics posterior methods were much stronger under load OOD.

### ABC

- The range/bias physics switch reached macro point IoU 0.7726.
- An ID-only generic residual GBR reached 0.7483 and was the stronger post-NMS baseline.
- A declared-shift-assisted residual GBR reached 0.8303, but it used labeled declared regimes and is diagnostic only.
- Joint-shift outer regions remained inefficient, with area ratio above 3.

### PDE

- Under the same QoI stopping rule, cold-start QoI Newton was faster than learned warm-start QoI Newton on ID and ordinary shift.
- The earlier v9 speedup was primarily a certificate-stopping effect rather than a pure learned-warm-start effect.
- Previous-query warm starts were useful on random-field sequences.

### UQ and operational

- Rank-cost was not uniquely better than cheapest-first or shortest-effort in v10.
- q80 produced the highest average operational utility; q90 provided a lower miss rate.
- Final expiry rechecks kept harmful approvals at zero.

## Claim boundaries

This is a synthetic benchmark. It is not a C-MAPSS or BDD100K result. The PHT-style two-stage proxy is not a reproduction of the published three-stage PHT implementation. Declared-shift-assisted results are not primary unknown-OOD comparisons. Real-data smoke tests remain gated because the required datasets were not available in the isolated runtime.
