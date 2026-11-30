"""Operational v5: pre-issued safe expiry with calibrated latency-aware job selection."""
from __future__ import annotations

import csv
import json
from fractions import Fraction as Q
from pathlib import Path
from time import perf_counter

import numpy as np

from pht_abc_pinn_v3.operational import DecisionSnapshot, certify_expiry, validate_completion, finite_event_mass, conditional_remaining_risk
from pht_abc_pinn_v4.operational import _largest_certificate

HORIZON=20.;THRESHOLDS=(.2,.5,.8);GRID=(1.,3.,5.,8.,10.,15.,19.);BETA=.1
JOBS={"fast":{"gain":.65,"cost":.04,"loc":2.5,"scale":.45},"slow":{"gain":1.0,"cost":.10,"loc":7.0,"scale":1.5}}


def _csv(path,rows):
    if not rows:return
    with Path(path).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def _upper_quantile(x,beta):
    x=np.sort(np.asarray(x,float));k=int(np.ceil((len(x)+1)*(1-beta)))-1
    return float("inf") if k>=len(x) else float(x[max(0,k)])


def run_experiment(output_dir,seeds):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);rows=[];started=perf_counter();checks={"harmful":0,"expired_commit":0,"snapshot":0}
    for seed in seeds:
        rng=np.random.default_rng(111_000_000+int(seed))
        for case in range(120):
            times=rng.integers(1,3001,48);weights=rng.integers(1,21,48);z=int(weights.sum());mass=lambda t:finite_event_mass(times,weights,t)/z;fh=mass(HORIZON)
            # Latency calibration is independent of the test draw.
            cal={name:np.maximum(.05,rng.normal(spec["loc"],spec["scale"],39)) for name,spec in JOBS.items()}
            test={name:float(max(.05,rng.normal(spec["loc"],spec["scale"]))) for name,spec in JOBS.items()}
            for threshold in THRESHOLDS:
                snap=DecisionSnapshot(f"v5-{seed}-{case}-{threshold}","h1","fixed-plan",HORIZON,threshold);cert=_largest_certificate(snap,fh,mass,GRID)
                expiry=0. if cert is None else float(cert.deadline)
                choices={
                    "fast_only":"fast" if cert is not None else None,
                    "mean_latency":None,
                    "quantile_latency":None,
                }
                eligible_mean=[n for n in JOBS if float(np.mean(cal[n]))<=expiry]
                eligible_q=[n for n in JOBS if _upper_quantile(cal[n],BETA)<=expiry]
                if eligible_mean:choices["mean_latency"]=max(eligible_mean,key=lambda n:JOBS[n]["gain"]-JOBS[n]["cost"])
                if eligible_q:choices["quantile_latency"]=max(eligible_q,key=lambda n:JOBS[n]["gain"]-JOBS[n]["cost"])
                for method,job in choices.items():
                    latency=None if job is None else test[job];result={"accepted":False}
                    if job is not None:result=validate_completion(cert,snap,latency)
                    risk=conditional_remaining_risk(fh,mass(latency if latency is not None else 0.));beneficial=risk>Q(threshold)
                    accepted=bool(result["accepted"] and beneficial);harmful=bool(result["accepted"] and not beneficial)
                    cost=0. if job is None else JOBS[job]["cost"];gain=0. if job is None else (JOBS[job]["gain"] if accepted else 0.)
                    net=gain-cost
                    checks["harmful"]+=int(harmful);checks["expired_commit"]+=int(job is not None and latency>expiry and result["accepted"])
                    changed=DecisionSnapshot(snap.posterior_version,"h2",snap.plan_id,snap.horizon,snap.threshold);checks["snapshot"]+=int(job is not None and validate_completion(cert,changed,latency)["accepted"])
                    rows.append({"data_seed":int(seed),"case":case,"threshold":threshold,"method":method,"job":job or "none","expiry":expiry,"latency":latency,"deadline_miss":int(job is not None and latency>expiry),"accepted":int(accepted),"beneficial":int(beneficial),"harmful":int(harmful),"net_value":net,"cost":cost,"gain":gain})
    if any(checks.values()):raise AssertionError(checks)
    _csv(out/"latency_cases.csv",rows)
    summary=[]
    for method in ("fast_only","mean_latency","quantile_latency"):
        s=[r for r in rows if r["method"]==method]
        summary.append({"method":method,"rows":len(s),"started":sum(r["job"]!="none" for r in s),"deadline_misses":sum(r["deadline_miss"] for r in s),"accepted":sum(r["accepted"] for r in s),"harmful":sum(r["harmful"] for r in s),"mean_net_value":float(np.mean([r["net_value"] for r in s])),"mean_cost":float(np.mean([r["cost"] for r in s]))})
    result={"module":"operational_v5","config":{"seeds":list(map(int,seeds)),"latency_miscoverage":BETA,"grid":list(GRID),"jobs":JOBS},"summary":summary,"checks":checks,"elapsed_seconds":perf_counter()-started,"limitations":["Synthetic finite-law risks and Gaussian latency mechanisms.","Latency calibration protects only the declared hardware/job distribution.","Completion is still checked against the exact pre-issued certificate before commit."]}
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False));return result
