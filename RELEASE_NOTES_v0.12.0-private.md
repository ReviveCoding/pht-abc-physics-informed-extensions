# v0.12.0 Private Research Release

Private research checkpoint for the PHT–ABC physics-informed extensions project.

## Included

- Multi-axis PHT quality diagnostics with hard load-OOD shielding
- Cross-family ABC NMS applicability study
- Observable-group metric-depth outer calibration
- Certified PDE pre-solve routing with cold fallback
- Heterogeneous-action UQ benchmark
- Paper-specified three-stage PHT architecture scaffold
- Frozen v1-v11 research history and v12 selected results

## Verified

- 229 cumulative regression and contract tests passed
- 261-file source manifest verified
- Source-first and code/results archives passed ZIP integrity checks
- 0 PDE bound violations
- 0 PDE linear-solver fallbacks
- 100% final PDE certification after fallback
- 0 secret or current-path findings in the prepared source tree

## Packaging corrections applied before release

- Restored `docs/research_history/v3/first_run_failure.log`, which was referenced by the source manifest but missing from the prior source-first ZIP
- Corrected the v12 experiment-matrix test count from 227 to 229
- Regenerated and reverified `SOURCE_MANIFEST.sha256`

## Claim boundaries

- This is a private research release, not an open-source distribution. No license is granted.
- C-MAPSS multi-seed numerical reproduction was not completed in v12.
- The PHT implementation is an architecture scaffold, not a completed numerical reproduction of the published MATLAB/Simulink results.
- BDD100K was not executed.
- ABC unknown-shift selection generalized only to the declared detection-range shift study.
- The PDE router was evaluated on a manufactured 4,096-DOF problem family.
- The richer-action UQ result is a synthetic proof-of-mechanism with a 100% full-information ceiling.

## Recommended use

Use this release as a frozen private research checkpoint for continued experiments, review, and reproducibility. Do not redistribute without the repository owner's permission.
