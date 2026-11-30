# PHT/ABC Physics-Informed Extensions v12: Bottleneck-Resolution Results

## Executive summary

v12 implements the highest-priority bottleneck fixes while preserving v1-v11. The multi-axis PHT gate reduces synthetic macro RMSE by 56.3% versus tri-regime and recovers 79.3% of the expert-oracle gap. A leave-one-shift-family-out ABC selector generalizes only to range shift, so unknown-shift applicability remains unresolved. Observable group metric-depth calibration improves the coverage-area trade-off but joint shift remains slightly above the area target. A learned PDE pre-solve router reduces certified mean time by 23.8% on a declared 4,096-DOF manufactured family. Richer UQ actions make value-aware policies useful in simulation. The paper-specified three-stage PHT architecture scaffold is implemented and unit-tested; C-MAPSS multi-seed numerical reproduction and BDD100K remain explicitly gated.

## Verified results

- PHT macro RMSE: 7.6204 to 3.3337.
- PDE certified time: 8.412 ms to 6.412 ms, zero bound violations.
- UQ shift budget 10: 58.1% to 92.2% success with lower mean cost.
- 229 cumulative tests passed.

## Boundaries

These results do not establish arbitrary-shift guarantees, faithful published-PHT reproduction, BDD100K superiority, or general PDE acceleration. See the claim matrix and negative-results log.
