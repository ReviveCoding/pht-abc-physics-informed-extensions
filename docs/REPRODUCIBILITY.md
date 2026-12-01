# Reproducibility

The current release includes verified real-data inputs, case-level measurements and a replay procedure for each experiment. [v0.13 reproduction](v13/REPRODUCE.md)

## Supported environments

- Python 3.12
- Python 3.13
- Linux and Windows-compatible source paths

## Local verification

```bash
python -m pip install -e .
python scripts/repository_audit.py
python scripts/run_tests.py
python -m build
```

Threaded numerical libraries are constrained in CI to reduce timing and convergence variability.

## Source manifest

`SOURCE_MANIFEST.sha256` records SHA-256 digests for all tracked source and compact result files in the release tree. The manifest excludes itself, transient caches, generated result directories, virtual environments, and distribution archives.

Regenerate the manifest after an intentional source change:

```bash
python scripts/repository_audit.py --write-manifest
```

Verify the repository without modifying it:

```bash
python scripts/repository_audit.py
```

## External data

C-MAPSS and BDD100K are not included. Reproduction of external-data experiments requires authorized local copies and the documented data interfaces.

## Determinism and timing

Seeded numerical results are checked by regression and contract tests. Wall-clock measurements depend on hardware and operating-system scheduling; timing claims are limited to the declared benchmark conditions and should be re-measured on a new platform.
