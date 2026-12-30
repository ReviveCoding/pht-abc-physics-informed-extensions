# PHT-ABC Physics-Informed Extensions

When should a model leave a prediction alone? This study tests corrections to remaining useful life estimates, object localization and numerical solutions, including when to measure again or veto an update.

In 38,400 synthetic prognostics cases, the veto reduced harmful switches from 1,696 to 1,344 (20.75%) while macro RMSE rose from 3.414 to 3.426. [Results and limitations](docs/v13/CLAIM_MATRIX.md)

This public repository preserves the original checkpoint identifier `v0.13.0-private`.

## Research areas

- **PHT prognostics**: physical-health timestep representations, operating-condition-aware clocks, deterministic OOD shields, specialist routing, and selective RUL prediction.
- **ABC localization**: confidence-aware box correction, geometry and range diagnostics, NMS-aware candidate selection, and calibrated outer regions.
- **Certified numerical decisions**: sparse PDE solvers with QoI certificates, pre-solve routing, and safe fallback.
- **Value-aware observation**: heterogeneous measurement actions, uncertainty-aware selection, and deadline-aware execution.

## v0.13.0 results

| Experiment | Result |
|---|---|
| Synthetic PHT, 30 confirmation seeds | The veto reduced harmful switches from 1,696 to 1,344 across 38,400 cases, preventing a net 352 harmful switches (20.75%). Macro RMSE changed from 3.414 to 3.426. |
| C-MAPSS, four subsets and 30 training seeds | Mean RMSE was 25.212 with the historical development axis, 24.444 after correction, 23.179 for HGB, and 23.153 for guarded routing. The paired guarded-minus-HGB interval spans zero. |
| Synthetic ABC joint shift | Point selection fitted on the separate shifts reduced NMS loss from 0.04339 to 0.02631. A separately calibrated region covered 91.25% of 2,400 fresh joint-shift scenes at an area ratio of 2.417. |
| Historical BDD100K, 2,498 images | Seven-class AP was 0.152641 for the detector, 0.149248 for full ABC, and 0.153368 for development-selected class fractions. On matched objects, the buffered region covered 90.98% of eligible images at an area ratio of 3.282. |
| Manufactured PDE, 4,096 DOF | Full-request mean latency was 8.688 ms cold, 6.924 ms with a fixed warm start and 14.424 ms with the learned router. All 4,800 requests in each of two runs met tolerance. |

[Source and experiment index](docs/v13/EVIDENCE.md) · [Claim matrix](docs/v13/CLAIM_MATRIX.md) · [Real-data audit](docs/v13/REAL_DATA_AUDIT.json) · [Reproduction commands](docs/v13/REPRODUCE.md) · [Numerical results](selected_results/v13/summary.json)

## v0.12.0 highlights

- A multi-axis PHT quality gate reduced equal-weight synthetic macro RMSE from **7.6204 to 3.3337** while preserving declared load-OOD branches through hard shields.
- A conservative cross-family ABC selector reduced detection-range NMS loss from **0.03317 to 0.02717**. Generalization to geometry-bias and joint-shift families remains unresolved.
- Observable-group metric-depth calibration improved the coverage-area trade-off, reaching **88.5% coverage at 3.09 area ratio** under the declared joint shift.
- A pre-solve PDE router reduced certified mean solve time from **8.412 ms to 6.412 ms** on the declared 4,096-DOF manufactured family, with zero bound violations.
- Heterogeneous observation actions made value-aware selection useful in the declared simulation, increasing shift success from **58.1% to 92.2%** at budget 10 while reducing mean cost.

These are scoped research results, not production guarantees. See [Claim Boundaries](docs/CLAIM_BOUNDARIES.md).

## Installation

Python 3.12 or 3.13 is recommended.

```bash
python -m pip install --upgrade pip
python -m pip install -e .
```

## Verification

Run the repository audit and all cumulative test suites:

```bash
python scripts/repository_audit.py
python scripts/verify_v13.py
python scripts/run_tests.py
```

The current release runs 241 cumulative tests and reconstructs the v13 numerical summary from its result tables.

## Replaying the v0.13 experiments

The verification command above reads the stored tables. For a fresh replay, follow the [v0.13 execution order](docs/v13/REPRODUCE.md) in a new output directory. Run the vision study before the region study so that the latter reads the newly produced `vision/policy.json`.

The real-data runs require `CMAPSS_DATA` and three BDD inputs, `BDD_VAL_LABELS`, `BDD_MANIFESTS` and the frozen `BDD_PREDICTIONS_ZIP`. Once the studies finish, `python scripts/verify_v13.py --replay "$out"` compares 133 deterministic files. Keep timing measurements separate when comparing machines.

## Reproducing the v0.12 synthetic benchmark

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pht_abc_pinn_v12.run --out results/v12_reproduced
```

PowerShell:

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python -m pht_abc_pinn_v12.run --out results/v12_reproduced
```

## Data

External datasets are not distributed in this repository.

- C-MAPSS experiments require an authorized local copy of the NASA dataset.
- BDD100K experiments require authorized images, annotations, and detector predictions.
- No real-data superiority claim is made for v0.12.0-private.

## Repository layout

```text
src/                 Versioned research modules, v1 through v13
tests/               Cumulative regression and contract tests
benchmarks/          Baseline definitions and frozen reference registries
scripts/             Test, audit, experiment, and packaging utilities
docs/                Method notes, claim boundaries, and research records
selected_results/    Compact machine-readable result snapshots
```

## Reproducibility

The source manifest, environment-independent audit, and CI workflow are documented in [Reproducibility](docs/REPRODUCIBILITY.md).

## Citation

Citation metadata is provided in `CITATION.cff`. The project is publicly readable and remains proprietary.

## License

Copyright 2026 Jinwoo Bae. All rights reserved. No open-source license is granted. See `LICENSE` and `PRIVATE_RESEARCH_STATUS.md`.

## Technical report

[PDF, 12 pages](TECHNICAL_REPORT.pdf) · [LaTeX source](TECHNICAL_REPORT.tex) · [Short report](TECHNICAL_REPORT.md)
