from __future__ import annotations
import argparse,sys,platform
from pathlib import Path
from datetime import datetime,timezone
from time import perf_counter
import numpy as np,scipy,sklearn,torch
from .common import SEED_POOLS,dump_json,sha256
from . import pht,vision,pde,uq,operational
def source_hashes(root):return {str(p.relative_to(root)):sha256(p) for p in sorted((root/'src').rglob('*.py'))}
def main(argv=None):
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='results/v10_final');ap.add_argument('--branches',default='pht,vision,pde,uq,operational');args=ap.parse_args(argv);out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True);root=Path(__file__).resolve().parents[2];before=source_hashes(root);branches=[x for x in args.branches.split(',') if x];started=perf_counter();results={};times={};funcs={'pht':pht.run_experiment,'vision':vision.run_experiment,'pde':pde.run_experiment,'uq':uq.run_experiment,'operational':operational.run_experiment}
    for b in branches:t=perf_counter();results[b]=funcs[b](out/b);times[b]=perf_counter()-t
    after=source_hashes(root);meta={'release':'0.10.0','started_utc':datetime.now(timezone.utc).isoformat(),'seed_pools':{k:list(v) for k,v in SEED_POOLS.items()},'execution_order':branches,'source_unchanged_during_run':before==after,'source_sha256':after,'branch_wall_seconds':times,'total_wall_seconds':perf_counter()-started,'environment':{'python':sys.version.split()[0],'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'torch':torch.__version__,'platform':platform.platform()},'scope':'Synthetic v10 standard-baseline benchmark; not C-MAPSS, BDD100K, or a production PDE benchmark.'};dump_json(out/'run_metadata.json',meta);dump_json(out/'v10_results.json',{'metadata':meta,'results':results});return 0
if __name__=='__main__':raise SystemExit(main())
