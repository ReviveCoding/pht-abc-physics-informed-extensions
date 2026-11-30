"""Sequential v7 gap-directed asymmetric physics experiments."""
from __future__ import annotations
import argparse,hashlib,importlib,json,os,platform,sys
from datetime import datetime,timezone
from pathlib import Path
from time import perf_counter
BRANCHES=["pht","vision","pde","uq","operational"]

def source_hashes(root):
    paths=[]
    for name in ("pht_abc_pinn","pht_abc_pinn_v2","pht_abc_pinn_v3","pht_abc_pinn_v4","pht_abc_pinn_v5","pht_abc_pinn_v6","pht_abc_pinn_v7","tests_v7"):
        paths.extend((root/name).glob("*.py"))
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}

def run(output_dir,seeds,branches):
    root=Path(__file__).resolve().parents[1];out=Path(output_dir).resolve();out.mkdir(parents=True,exist_ok=True)
    for n in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
        if os.environ.get(n)!="1":raise RuntimeError(f"Set {n}=1")
    import numpy,scipy
    meta={"release":"0.7.0","started_utc":datetime.now(timezone.utc).isoformat(),"data_seeds":list(map(int,seeds)),"execution_order":branches,"source_sha256":source_hashes(root),"branch_wall_seconds":{},"environment":{"python":sys.version.split()[0],"numpy":numpy.__version__,"scipy":scipy.__version__,"platform":platform.platform()},"scope":"Synthetic v7 gap-directed experiments: direct PHT expert selection, independent-cue ABC, sparse anytime-certified PDE, ceiling-directed UQ and group-SLA latency."}
    results={};start=perf_counter()
    def save():
        (out/"run_metadata.json").write_text(json.dumps(meta,indent=2,allow_nan=False));(out/"all_results.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    save()
    for branch in branches:
        t=perf_counter();results[branch]=importlib.import_module("pht_abc_pinn_v7."+branch).run_experiment(out/branch,seeds);meta["branch_wall_seconds"][branch]=perf_counter()-t;save()
    meta.update(finished_utc=datetime.now(timezone.utc).isoformat(),total_wall_seconds=perf_counter()-start,source_unchanged_during_run=source_hashes(root)==meta["source_sha256"]);save()
    if not meta["source_unchanged_during_run"]:raise RuntimeError("Source changed during run")
    return results

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=Path("results/v7"));p.add_argument("--seeds",type=int,nargs="+",default=[101,202,303]);p.add_argument("--branches",nargs="+",choices=BRANCHES,default=BRANCHES);a=p.parse_args();run(a.out,a.seeds,a.branches)
