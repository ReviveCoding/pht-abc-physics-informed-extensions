# PHT·ABC physical extensions v8

Synthetic confirmatory implementation with disjoint training, selector, calibration and final seed pools.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m pht_abc_pinn_v8.run --out results/v8

python -m unittest discover -s tests_v8 -v
```
