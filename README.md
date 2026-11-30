# PHT-ABC Physics-Informed Extensions

Reliability-first research code for remaining-useful-life prognostics, object-localization correction, calibrated uncertainty, certified PDE routing, and value-aware measurement decisions.

This is a private research repository. The current checkpoint is **v0.12.0-private**.

## Research areas

- **PHT prognostics**: physical-health timestep representations, operating-condition-aware clocks, deterministic OOD shields, specialist routing, and selective RUL prediction.
- **ABC localization**: confidence-aware box correction, geometry and range diagnostics, NMS-aware candidate selection, and calibrated outer regions.
- **Certified numerical decisions**: sparse PDE solvers with QoI certificates, pre-solve routing, and safe fallback.
- **Value-aware observation**: heterogeneous measurement actions, uncertainty-aware selection, and deadline-aware execution.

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
python scripts/run_tests.py
```

The polished v1-v12 snapshot contains **229 passing tests**.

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
src/                 Versioned research modules, v1 through v12
tests/               Cumulative regression and contract tests
benchmarks/          Baseline definitions and frozen reference registries
scripts/             Test, audit, experiment, and packaging utilities
docs/                Method notes, claim boundaries, and research records
selected_results/    Compact machine-readable result snapshots
```

## Reproducibility

The source manifest, environment-independent audit, and CI workflow are documented in [Reproducibility](docs/REPRODUCIBILITY.md).

## Citation

Citation metadata is provided in `CITATION.cff`. The repository remains private and proprietary.

## License

Copyright 2026 Jinwoo Bae. All rights reserved. No open-source license is granted. See `LICENSE` and `PRIVATE_RESEARCH_STATUS.md`.
