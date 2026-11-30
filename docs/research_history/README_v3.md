# PHT and ABC follow-up implementation, release 0.3.0

This release adds pht_abc_pinn_v3, tests_v3, docs_v3, protocol_v3.json and results/v3. The 418 files restored from the v2 archive are preserved byte for byte. No original PHT LSTM or full ABC detector benchmark is claimed; all new experiments use declared synthetic mechanisms.

## Reproduce the final CPU protocol

Use Python 3.12 with requirements.txt. From this directory:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pht_abc_pinn_v3.run --out results/v3_reproduced --seeds 101 202 303
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests_v2 -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests_v3 -v
```

The complete release includes the frozen v2 checkpoints consumed by v3. Keep their relative paths. Use a new output directory to retain the released run. All branch experiments run sequentially and report wall time; do not run another experiment concurrently for timing comparisons.

| Module | New implementation | Main controls |
| --- | --- | --- |
| pht | Matched normalized posterior, evidence mixtures, deployment-aligned sensor bridge, goal-specific identifiability, paired plan bounds | Parametric posterior, fixed mixture, teacher-input head |
| vision | Envelope-bounded raw-GT network, frozen-basis empirical and robust QP, scene-level fresh calibration | Clipped-GT network, per-edge geometry closed form, preserved ABC |
| pde | Joint signed-error witness, exact stored-endpoint verification, residual Gram recertification, exact early no-op | One/full Newton, single-ball and fresh/cache joint controls, matched gate-disabled control |
| uq | Signed maximum-family calibration, passive acquisition for fixed positive horizon and absolute budgets | Single/duplicate/dev-selected/Bonferroni/weak-expanded families, random acquisition |
| operational | Fixed-deadline survival certificate, shared masses and state-version invalidation | Stale and completion-exact decisions in finite-law replay |

## Evidence and interpretation

protocol_v3.json fixes the final pilot sizes and comparisons. results/v3/run_metadata.json records source hashes, runtime, dependency versions and baseline preservation. results/v3/verification_summary.json records the completed test suites and contract audits. Branch folders retain raw rows, predictions, checkpoints, exact witnesses and data provenance needed to inspect the reported claims.

PHT posterior evaluation reuses the prior paired observations and is not a fresh confirmatory test. The alignment, UQ and PDE paths use new declared seeds. Vision uses a bounded rejection-defined population, explicitly different from the original unbounded v2 generator. No table should silently combine their absolute scores as one benchmark.

The main Korean report explains the algorithmic changes, positive and negative results, computational costs, limitations and next research decisions. No preview or GUI viewer is opened by any script.
