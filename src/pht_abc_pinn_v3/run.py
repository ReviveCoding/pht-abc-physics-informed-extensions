"""Frozen sequential v3 experiments, with complete archived baseline audit."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter


BRANCHES=["pht","vision","pde","uq","operational"]


def source_hashes(root):
    paths=[]
    for name in ("pht_abc_pinn","pht_abc_pinn_v2","pht_abc_pinn_v3","tests","tests_v2","tests_v3"):
        paths.extend((root/name).glob("*.py"))
    paths.extend(root/name for name in ("protocol.json","protocol_v2.json","protocol_v3.json","requirements.txt"))
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def baseline_integrity(root):
    expected=json.loads((root/"docs_v3/baseline_file_hashes.json").read_text())
    mismatches=[]
    for name,digest in expected.items():
        p=root/name
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:mismatches.append(name)
    if mismatches:raise RuntimeError("Archived baseline changed: "+", ".join(mismatches))
    return {"archived_files_checked":len(expected),"all_preserved":True,
            "archive_sha256":"f916cb3b9e6731fc0326ac8247413ff0f3c1fd6f9a53ee9a9705ed779b7d7a36"}


def run(output_dir,seeds,branches):
    root=Path(__file__).resolve().parents[1];out=Path(output_dir).resolve();out.mkdir(parents=True,exist_ok=True)
    if len(set(seeds))!=len(seeds) or not seeds:raise ValueError("Unique data seeds required")
    for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
        if os.environ.get(name)!="1":raise RuntimeError(f"Set {name}=1 for sequential CPU protocol")
    import numpy, scipy
    meta={"release":"0.3.0","started_utc":datetime.now(timezone.utc).isoformat(),
        "execution_order":branches,"data_seeds":seeds,"source_sha256":source_hashes(root),
        "baseline_before":baseline_integrity(root),"branch_wall_seconds":{},
        "environment":{"python":sys.version.split()[0],"numpy":numpy.__version__,"scipy":scipy.__version__,
            "platform":platform.platform(),"logical_cpus":os.cpu_count(),
            "threads":{n:os.environ[n] for n in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")}},
        "study_scope":"Exploratory synthetic mechanism experiments. PHT posterior uses archived test observations for paired comparisons; alignment/PDE/vision/UQ use fresh declared splits. Original LSTM or full detector data are not reproduced.",
        "timing_scope":"Sequential local CPU execution, fixed branch order, no other experiment launched by this study concurrently. Host scheduling noise remains."}
    results={};t=perf_counter()
    def save():
        (out/"run_metadata.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
        (out/"all_results.json").write_text(json.dumps(results,indent=2,ensure_ascii=False,allow_nan=False))
    save()
    for branch in branches:
        print(json.dumps({"event":"branch_start","branch":branch,"utc":datetime.now(timezone.utc).isoformat()}),flush=True)
        module=importlib.import_module("pht_abc_pinn_v3."+branch);begin=perf_counter()
        try:
            results[branch]=module.run_experiment(out/branch,seeds)
        except Exception as exc:
            meta["failed_branch"]=branch;meta["exception"]=repr(exc);save();raise
        meta["branch_wall_seconds"][branch]=perf_counter()-begin;save()
        print(json.dumps({"event":"branch_complete","branch":branch,"seconds":meta["branch_wall_seconds"][branch]}),flush=True)
    meta.update(finished_utc=datetime.now(timezone.utc).isoformat(),total_wall_seconds=perf_counter()-t,
                source_unchanged_during_run=source_hashes(root)==meta["source_sha256"],baseline_after=baseline_integrity(root))
    save()
    if not meta["source_unchanged_during_run"]:raise RuntimeError("Experiment source changed during frozen run")
    print(json.dumps({"event":"run_complete","seconds":meta["total_wall_seconds"]}),flush=True)
    return results


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=Path("results/v3"))
    parser.add_argument("--seeds",type=int,nargs="+",default=[101,202,303])
    parser.add_argument("--branches",nargs="+",choices=BRANCHES,default=BRANCHES)
    args=parser.parse_args();run(args.out,args.seeds,args.branches)
