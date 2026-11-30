"""Sequential, inspectable follow-up runner. Existing release stays untouched."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import platform
import sys
from datetime import datetime,timezone
from pathlib import Path
from time import perf_counter


def source_hashes(root):
    files=[]
    for directory in ("pht_abc_pinn","pht_abc_pinn_v2","tests","tests_v2"):
        files.extend((root/directory).glob("*.py"))
    files.extend(root/name for name in ("protocol.json","protocol_v2.json","requirements.txt"))
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files) if p.is_file()}


def baseline_integrity(root):
    release=json.loads((root/"results/release/run_metadata.json").read_text())
    expected=release["source_sha256"]
    mismatch=[name for name,digest in expected.items() if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest]
    if mismatch:
        raise RuntimeError("Baseline source changed: "+", ".join(mismatch))
    return {"baseline_source_files_checked":len(expected),"matches":True}


def run(output_dir,seeds,branches):
    root=Path(__file__).resolve().parents[1]
    output_dir=Path(output_dir).resolve();output_dir.mkdir(parents=True,exist_ok=True)
    for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
        if os.environ.get(key)!="1":
            raise RuntimeError(f"Run with {key}=1 to keep declared CPU protocol")
    import numpy,scipy
    metadata={"started_utc":datetime.now(timezone.utc).isoformat(),"execution_order":branches,
              "data_seeds":seeds,"initialization_seeds":[11,29],"source_sha256":source_hashes(root),
              "baseline_integrity":baseline_integrity(root),
              "environment":{"python":sys.version.split()[0],"platform":platform.platform(),
                             "logical_cpu_count":os.cpu_count(),"numpy":numpy.__version__,"scipy":scipy.__version__,
                             "threads":{key:os.environ[key] for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")}},
              "timing_scope":"Sequential local CPU run, no simultaneous experimental job launched by this study; system scheduling noise remains.",
              "study_scope":"Exploratory synthetic follow-up; no real PHT LSTM or image detector benchmark reproduction.",
              "branch_wall_seconds":{}}
    (output_dir/"run_metadata.json").write_text(json.dumps(metadata,indent=2))
    results={};start=perf_counter()
    for branch in branches:
        print(json.dumps({"event":"branch_start","branch":branch,"utc":datetime.now(timezone.utc).isoformat()}),flush=True)
        module=importlib.import_module(f"pht_abc_pinn_v2.{branch}")
        before=perf_counter();results[branch]=module.run_experiment(output_dir/branch,seeds)
        metadata["branch_wall_seconds"][branch]=perf_counter()-before
        (output_dir/"all_results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2,allow_nan=False))
        (output_dir/"run_metadata.json").write_text(json.dumps(metadata,indent=2))
        print(json.dumps({"event":"branch_complete","branch":branch,"seconds":metadata["branch_wall_seconds"][branch]}),flush=True)
    metadata.update(finished_utc=datetime.now(timezone.utc).isoformat(),total_wall_seconds=perf_counter()-start,
                    source_unchanged_during_run=source_hashes(root)==metadata["source_sha256"])
    metadata["baseline_integrity_after"]=baseline_integrity(root)
    (output_dir/"run_metadata.json").write_text(json.dumps(metadata,indent=2))
    if not metadata["source_unchanged_during_run"]:
        raise RuntimeError("Source changed during final run; results cannot be released as a frozen run")
    print(json.dumps({"event":"run_complete","seconds":metadata["total_wall_seconds"]}),flush=True)
    return results


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=Path("results/v2"))
    parser.add_argument("--seeds",type=int,nargs="+",default=[101,202,303])
    parser.add_argument("--branches",nargs="+",choices=["pht","pde","uq","vision","integration","bridge","delay","clock"],
                        default=["pht","pde","uq","vision","integration","bridge","delay","clock"])
    args=parser.parse_args();run(args.out,args.seeds,args.branches)
