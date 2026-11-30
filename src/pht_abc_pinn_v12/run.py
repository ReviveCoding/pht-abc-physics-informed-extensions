from __future__ import annotations
import argparse, platform, sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
import numpy as np, scipy, sklearn
try:
    import torch
except Exception:
    torch = None
from .common import dump_json, SEED_POOLS
from . import pht, vision, pde, uq


def main(argv=None):
    ap = argparse.ArgumentParser(description='Run v12 bottleneck-resolution experiments.')
    ap.add_argument('--out', default='results/v12_final')
    ap.add_argument('--experiments', default='pht,vision,pde,uq')
    args = ap.parse_args(argv)
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    selected = {x.strip() for x in args.experiments.split(',') if x.strip()}
    jobs = [('pht', pht.run_experiment), ('vision', vision.run_experiment), ('pde', pde.run_experiment), ('uq', uq.run_experiment)]
    results = {}; times = {}; t0 = perf_counter()
    for name, fn in jobs:
        if name in selected:
            t = perf_counter(); results[name] = fn(out / name); times[name] = perf_counter() - t
    meta = {
        'release': '0.12.0',
        'finished_utc': datetime.now(timezone.utc).isoformat(),
        'selected': sorted(selected),
        'seed_pools': {k: list(v) for k, v in SEED_POOLS.items()},
        'branch_seconds': times,
        'total_seconds': perf_counter() - t0,
        'environment': {
            'python': sys.version.split()[0], 'numpy': np.__version__, 'scipy': scipy.__version__,
            'sklearn': sklearn.__version__, 'torch': getattr(torch, '__version__', None),
            'platform': platform.platform(),
        },
        'scope': 'Synthetic v12 bottleneck-resolution experiments. C-MAPSS multi-seed and BDD100K remain external-data gates unless their approved datasets are mounted.',
    }
    dump_json(out / 'v12_results.json', {'metadata': meta, 'results': results})
    dump_json(out / 'run_metadata.json', meta)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
