# PHT·ABC Physics-Informed Extensions v4

This release implements and evaluates targeted improvements identified from v3:

- extrapolation-guarded PHT clock and health-input ablations;
- ABC point-estimate and confidence-region separation;
- exact certification of a Newton correction proposal for the nonlinear PDE branch;
- development-selected conformal model subsets;
- maximum pre-issued decision expiry under a finite-law deadline model.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m pht_abc_pinn_v4.run --out results/v4_reproduced --seeds 101 202 303

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m unittest discover -s tests_v4 -v
```

The v4 report is `PHT_ABC_PINN_v4_Improvement_Experiments_KR.md`. Machine-readable results are in `results/v4/all_results.json`. This is a synthetic mechanism study, not a reproduction of the original PHT LSTM/C-MAPSS or ABC detector/BDD100K experiments.
