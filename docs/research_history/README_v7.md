# PHT-ABC Physics Extensions v7

Synthetic mechanism study. v7 preserves all earlier releases and adds direct expert selection, group calibration, independent physical cues, a sparse PDE benchmark, ceiling-directed UQ and group-SLA latency routing.

Run:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m pht_abc_pinn_v7.run --out results/v7 --seeds 101 202 303
python -m unittest discover -s tests_v7 -v
```
