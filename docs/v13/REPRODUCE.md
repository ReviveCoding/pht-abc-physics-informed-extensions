# Reproduce v0.13.0-private

Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, scikit-learn 1.8.0, PyTorch 2.15.0+cpu, XGBoost CPU 3.4.1 and pycocotools 2.0.11 produced the release measurements. The [source manifest](../../SOURCE_MANIFEST.sha256) covers the versioned programs and measurements. The [experiment index](EVIDENCE.md) identifies each comparison.

From a checkout of the release tag, install the project and run the portable checks.

```bash
python -m pip install -e .
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1
python scripts/repository_audit.py
python scripts/verify_v13.py
python scripts/run_tests.py
```

The synthetic experiments regenerate their inputs. The joint-specific region study consumes the point policy produced by the vision experiment. Use a fresh output directory for the replay.

```bash
out=results/v13_replay
python -m pht_abc_pinn_v13.pht "$out/pht"
python -m pht_abc_pinn_v13.vision "$out/vision"
python -m pht_abc_pinn_v13.outer "$out/vision/policy.json" "$out/outer"
python -m pht_abc_pinn_v13.pde "$out/pde"
```

For C-MAPSS, supply the directory containing the 12 original train, test and RUL text files for FD001 through FD004. Their byte digests are checked before training. The full run fits four predictors for each of 120 dataset and seed combinations. Worker count controls parallelism across fits.

```bash
python -m pht_abc_pinn_v13.cmapss "$CMAPSS_DATA" "$out/cmapss" --workers 4
```

For BDD, the annotation JSON, three original image-list files and the private frozen prediction archive are external inputs. The image-list directory contains firstHalf_train_images.txt, secondHalf_val_images.txt and secondHalf_test_images.txt. The preparation step checks all four source hashes and derives a local annotation cache. The scorer checks the archive, reconstructs all three detection shards, verifies their counts, applies the frozen quarantine and selects the blend on development images. Use the original byte streams for the checksums. The source archive is identified in the [input record](../../selected_results/v13/bdd/inputs.json).

```bash
mkdir -p "$out"
python -m pht_abc_pinn_v13.bdd_inputs "$BDD_VAL_LABELS" "$BDD_MANIFESTS" "$out/annotations.json.gz"
python -m pht_abc_pinn_v13.bdd "$BDD_PREDICTIONS_ZIP" "$out/annotations.json.gz" "$out/bdd"
python scripts/verify_v13.py --replay "$out"
```

The replay comparison covers 133 deterministic files and normalizes text line endings. The PDE runner checks each certificate against its requested tolerance and the manufactured reference, and records timing on the executing host. The timing tables include the first run and a second execution. The learned time model is itself fitted to measured solve times. The release CI recomputes numerical summaries from the checked-in result rows and runs the regression suites on Python 3.12 and 3.13. Full external-data retraining and prediction scoring were executed separately from CI.
