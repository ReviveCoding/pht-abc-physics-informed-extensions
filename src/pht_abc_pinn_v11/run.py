from __future__ import annotations
import argparse,platform,sys
from pathlib import Path
from datetime import datetime,timezone
from time import perf_counter
import numpy as np,scipy,sklearn,torch
from .common import dump_json,SEED_POOLS
from . import pht,vision,pde,uq,audit
def main(argv=None):
    ap=argparse.ArgumentParser();ap.add_argument("--out",default="results/v11_final");ap.add_argument("--experiments",default="2,3,4,5,6,7,9");a=ap.parse_args(argv);out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True);root=Path(__file__).resolve().parents[2];selected={int(x) for x in a.experiments.split(",") if x};t0=perf_counter();results={};times={}
    jobs=[("pht",{2},pht.run_experiment),("vision",{3,4,5},vision.run_experiment),("pde",{6},pde.run_experiment),("uq",{7},uq.run_experiment)]
    for name,ids,fn in jobs:
        if selected&ids:
            t=perf_counter();results[name]=fn(out/name);times[name]=perf_counter()-t
    if 9 in selected:
        t=perf_counter();results["audit"]=audit.run_audit(root,out/"audit");times["audit"]=perf_counter()-t
    meta={"release":"0.11.0","finished_utc":datetime.now(timezone.utc).isoformat(),"experiments":sorted(selected),"seed_pools":{k:list(v) for k,v in SEED_POOLS.items()},"branch_seconds":times,"total_seconds":perf_counter()-t0,"environment":{"python":sys.version.split()[0],"numpy":np.__version__,"scipy":scipy.__version__,"sklearn":sklearn.__version__,"torch":torch.__version__,"platform":platform.platform()},"scope":"Synthetic experiments 2-7 and reproducibility experiment 9; real-data experiments 1/8 require approved local datasets."}
    dump_json(out/"v11_results.json",{"metadata":meta,"results":results});dump_json(out/"run_metadata.json",meta);return 0
if __name__=="__main__":raise SystemExit(main())
