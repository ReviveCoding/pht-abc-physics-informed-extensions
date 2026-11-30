"""Sequential v9 confirmatory experiments."""
from __future__ import annotations
import argparse,hashlib,importlib,json,os,platform,sys
from datetime import datetime,timezone
from pathlib import Path
from time import perf_counter
from pht_abc_pinn_v9.common import SEED_POOLS
BRANCHES=["pht","vision","pde","uq","operational"]

def source_hashes(root):
    paths=[]
    for name in ("pht_abc_pinn","pht_abc_pinn_v2","pht_abc_pinn_v3","pht_abc_pinn_v4","pht_abc_pinn_v5","pht_abc_pinn_v6","pht_abc_pinn_v7","pht_abc_pinn_v8","pht_abc_pinn_v9","tests_v9"):
        paths.extend((root/name).glob("*.py"))
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}

def run(output_dir,seeds=None,branches=None):
    root=Path(__file__).resolve().parents[1];out=Path(output_dir).resolve();out.mkdir(parents=True,exist_ok=True);branches=branches or BRANCHES;seeds=tuple(seeds or SEED_POOLS["confirmation"])
    for n in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
        if os.environ.get(n)!="1":raise RuntimeError(f"Set {n}=1")
    import numpy,scipy,sklearn
    meta={"release":"0.9.0","started_utc":datetime.now(timezone.utc).isoformat(),"seed_pools":{k:list(v) for k,v in SEED_POOLS.items()},"final_seeds":list(map(int,seeds)),"execution_order":branches,"source_sha256":source_hashes(root),"branch_wall_seconds":{},"environment":{"python":sys.version.split()[0],"numpy":numpy.__version__,"scipy":scipy.__version__,"sklearn":sklearn.__version__,"platform":platform.platform()},"scope":"Synthetic v9 confirmatory experiments: tri-regime PHT, physical residual correction and calibrated error ranking, bias-conditional ABC, audited sparse QoI solve, ceiling-aware UQ and UCB-SLA latency."}
    results={};start=perf_counter()
    def save():
        (out/'run_metadata.json').write_text(json.dumps(meta,indent=2,allow_nan=False));(out/'all_results.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    save()
    for branch in branches:
        t=perf_counter();results[branch]=importlib.import_module('pht_abc_pinn_v9.'+branch).run_experiment(out/branch,seeds);meta['branch_wall_seconds'][branch]=perf_counter()-t;save()
    meta.update(finished_utc=datetime.now(timezone.utc).isoformat(),total_wall_seconds=perf_counter()-start,source_unchanged_during_run=source_hashes(root)==meta['source_sha256']);save()
    if not meta['source_unchanged_during_run']:raise RuntimeError('Source changed during run')
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('results/v9'));p.add_argument('--seeds',type=int,nargs='+',default=list(SEED_POOLS['confirmation']));p.add_argument('--branches',nargs='+',choices=BRANCHES,default=BRANCHES);a=p.parse_args();run(a.out,a.seeds,a.branches)
