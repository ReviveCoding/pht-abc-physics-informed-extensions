# v12 Claim Matrix

| Claim | Status | Evidence | Boundary |
|---|---|---|---|
| Multi-axis failure-mode diagnosis improves the synthetic PHT specialist system | Supported | Calibrated gate macro RMSE 3.3337 vs tri-regime 7.6204; 10/10 seed macro improvement | Synthetic corruption benchmark; C-MAPSS multi-seed transfer not rerun |
| Hard load-OOD shields preserve the prior physics branches | Supported | Exact zero switching and zero RMSE change in heldout-load, heldout-noisy, and future-load-shift conditions | Declared support detector in synthetic data |
| The multi-axis gate closes most of the available specialist-selection gap | Supported with caveat | 79.3% oracle-gap recovery | Candidate set and corruption generator are fixed |
| An unknown-shift ABC selector generalizes across all shift families | Not supported | Leave-range improves NMS loss, while leave-bias and leave-joint collapse to the incumbent | Synthetic fixed-density matched-box benchmark |
| Observable group metric-depth calibration improves the outer-region trade-off | Partially supported | ID/geometry area falls strongly; range/joint coverage moves closer to target | Joint area remains 3.09 and coverage 88.5% |
| A pre-solve PDE router reduces certified solve time | Supported on declared benchmark | 23.8% lower mean time than cold, 100% certified, zero bound violations | Manufactured 4,096-DOF family; not the prior 16,384-DOF benchmark |
| Richer observation actions make value-aware UQ policies useful | Supported in simulation | Shift budget-10 myopic success gain 34.1 pp with lower cost | Synthetic conjugate-normal action model |
| v12 implements the paper-specified faithful PHT architecture scaffold | Supported as implementation only | Three networks, reference selection, temporal re-indexing, engine architecture, and RUL cap are unit-tested | No numerical reproduction claim |
| v12 establishes faithful PHT performance reproduction or BDD100K superiority | Not tested | Required raw data/repeated training or BDD100K assets were unavailable | No real-data superiority claim |
