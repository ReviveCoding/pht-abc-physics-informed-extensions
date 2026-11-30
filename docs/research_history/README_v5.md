# PHT–ABC Physics-Informed Extension v5

This release preserves v1–v4 and adds fresh synthetic mechanism experiments for:

1. observable PHT clock and representation routing,
2. scene-level geometry-bias-aware ABC fusion,
3. heteroscedastic directional outer-box scaling,
4. multi-radius certified PDE correction and solver routing,
5. diversity/cost-aware UQ family selection,
6. latency-quantile-aware safe-expiry job selection.

It is not a reproduction of the original three-LSTM PHT/C-MAPSS benchmark or the original RGB ABC/BDD100K benchmark.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m pht_abc_pinn_v5.run --out results/v5_reproduced --seeds 101 202 303

for d in tests tests_v2 tests_v3 tests_v4 tests_v5; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m unittest discover -s "$d" -v
done
```
