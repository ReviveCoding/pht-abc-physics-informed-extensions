"""Sequential v4 targeted follow-up experiments."""
from __future__ import annotations
import argparse, hashlib, importlib, json, os, platform, sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

BRANCHES=["pht","vision","pde","uq","operational"]

def source_hashes(root):
    paths=[]
    for name in ("pht_abc_pinn","pht_abc_pinn_v2","pht_abc_pinn_v3","pht_abc_pinn_v4","tests_v4"):
        paths.extend((root/name).glob("*.py"))
    paths.extend(p for p in (root/"protocol_v4.json",root/"requirements.txt") if p.exists())
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}

def run(output_dir,seeds,branches):
    root=Path(__file__).resolve().parents[1];out=Path(output_dir).resolve();out.mkdir(parents=True,exist_ok=True)
    if len(set(seeds))!=len(seeds) or not seeds:raise ValueError("Unique seeds required")
    for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
        if os.environ.get(name)!="1":raise RuntimeError(f"Set {name}=1")
    import numpy,scipy
    meta={"release":"0.4.0","started_utc":datetime.now(timezone.utc).isoformat(),"data_seeds":seeds,"execution_order":branches,
          "source_sha256":source_hashes(root),"branch_wall_seconds":{},"environment":{"python":sys.version.split()[0],"numpy":numpy.__version__,"scipy":scipy.__version__,"platform":platform.platform()},
          "scope":"Fresh targeted synthetic follow-up. Frozen v2/v3 checkpoints are reused where declared; no original LSTM or RGB detector reproduction."}
    results={};started=perf_counter()
    def save():
        (out/"run_metadata.json").write_text(json.dumps(meta,indent=2,allow_nan=False));(out/"all_results.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    save()
    for branch in branches:
        t=perf_counter();results[branch]=importlib.import_module("pht_abc_pinn_v4."+branch).run_experiment(out/branch,seeds)
        meta["branch_wall_seconds"][branch]=perf_counter()-t;save()
    meta.update(finished_utc=datetime.now(timezone.utc).isoformat(),total_wall_seconds=perf_counter()-started,
                source_unchanged_during_run=source_hashes(root)==meta["source_sha256"]);save()
    if not meta["source_unchanged_during_run"]:raise RuntimeError("Source changed during run")
    return results

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=Path("results/v4"));p.add_argument("--seeds",type=int,nargs="+",default=[101,202,303]);p.add_argument("--branches",nargs="+",choices=BRANCHES,default=BRANCHES)
    a=p.parse_args();run(a.out,a.seeds,a.branches)
