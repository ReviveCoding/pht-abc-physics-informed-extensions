# PHT/ABC/PINN v6

Physics-first calibrated boundary routing experiments.  The v6 package compares
rule-only, learned-only, hierarchical rule+calibrated-boundary and oracle or
strong numerical controls on the frozen v1-v5 synthetic mechanisms.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m pht_abc_pinn_v6.run --out results/v6 --seeds 101 202 303
```
