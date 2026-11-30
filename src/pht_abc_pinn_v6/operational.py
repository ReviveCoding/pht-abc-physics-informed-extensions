"""Operational v6: hierarchical latency feasibility and boundary utility."""
from __future__ import annotations

import csv,json
from fractions import Fraction as Q
from pathlib import Path
from time import perf_counter
import numpy as np

from pht_abc_pinn_v3.operational import DecisionSnapshot,validate_completion,finite_event_mass,conditional_remaining_risk
from pht_abc_pinn_v4.operational import _largest_certificate
from pht_abc_pinn_v5.operational import _upper_quantile,HORIZON,THRESHOLDS,GRID,JOBS

BETAS=(.05,.10,.20);MISS_PENALTY=.25


def _csv(path,rows):
    if not rows:return
    with Path(path).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def _route(cal,expiry,method,beta=.1):
    if expiry<=0:return None
    if method=="fast_only":return "fast"
    if method=="mean_latency":
        elig=[n for n in JOBS if float(np.mean(cal[n]))<=expiry]
        return max(elig,key=lambda n:JOBS[n]["gain"]-JOBS[n]["cost"]) if elig else None
    if method=="quantile":
        elig=[n for n in JOBS if _upper_quantile(cal[n],beta)<=expiry]
        return max(elig,key=lambda n:JOBS[n]["gain"]-JOBS[n]["cost"]) if elig else None
    if method=="hierarchical_expected":
        values=[]
        for n in JOBS:
            q95=_upper_quantile(cal[n],.05);q50=float(np.median(cal[n]))
            if q50>expiry:continue # clear red
            p=float(np.mean(np.asarray(cal[n])<=expiry))
            val=p*JOBS[n]["gain"]-JOBS[n]["cost"]
            # clear green gets a small reliability bonus; amber relies on the empirical boundary value.
            if q95<=expiry:val+=.01
            values.append((val,n))
        if not values:return None
        val,n=max(values)
        return n if val>0 else None
    raise ValueError(method)


def _episodes(seed,offset,n_cases):
    rng=np.random.default_rng(offset+seed);episodes=[]
    for case in range(n_cases):
        times=rng.integers(1,3001,48);weights=rng.integers(1,21,48);z=int(weights.sum());mass=lambda t:finite_event_mass(times,weights,t)/z;fh=mass(HORIZON)
        cal={name:np.maximum(.05,rng.normal(spec["loc"],spec["scale"],39)) for name,spec in JOBS.items()}
        test={name:float(max(.05,rng.normal(spec["loc"],spec["scale"]))) for name,spec in JOBS.items()}
        episodes.append((case,mass,fh,cal,test))
    return episodes


def _evaluate_episode(seed,case,mass,fh,cal,test,threshold,method,beta=.1):
    snap=DecisionSnapshot(f"v6-{seed}-{case}-{threshold}","h1","fixed-plan",HORIZON,threshold);cert=_largest_certificate(snap,fh,mass,GRID);expiry=0. if cert is None else float(cert.deadline)
    job=_route(cal,expiry,method,beta);lat=None if job is None else test[job];result={"accepted":False}
    if job is not None:result=validate_completion(cert,snap,lat)
    risk=conditional_remaining_risk(fh,mass(lat if lat is not None else 0.));beneficial=risk>Q(threshold)
    accepted=bool(result["accepted"] and beneficial);harmful=bool(result["accepted"] and not beneficial)
    cost=0. if job is None else JOBS[job]["cost"];gain=0. if job is None else (JOBS[job]["gain"] if accepted else 0.)
    return {"data_seed":int(seed),"case":case,"threshold":threshold,"method":method,"beta":beta if method=="quantile" else None,"job":job or "none","expiry":expiry,"latency":lat,"deadline_miss":int(job is not None and lat>expiry),"accepted":int(accepted),"beneficial":int(beneficial),"harmful":int(harmful),"net_value":gain-cost,"cost":cost,"gain":gain}


def run_experiment(output_dir,seeds):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);rows=[];selection=[];checks={"harmful":0,"expired_commit":0,"snapshot":0};start=perf_counter()
    for seed in seeds:
        dev=_episodes(seed,180_000_000,120);scores=[]
        for beta in BETAS:
            rr=[]
            for case,mass,fh,cal,test in dev:
                for th in THRESHOLDS:rr.append(_evaluate_episode(seed,case,mass,fh,cal,test,th,"quantile",beta))
            miss=np.mean([r["deadline_miss"] for r in rr]);net=np.mean([r["net_value"] for r in rr]);scores.append({"beta":beta,"mean_net":float(net),"miss_rate":float(miss),"objective":float(net-MISS_PENALTY*miss)})
        chosen=max(scores,key=lambda x:(x["objective"],x["mean_net"],-x["miss_rate"]))["beta"];selection.append({"data_seed":int(seed),"selected_beta":chosen,"grid":scores})
        for case,mass,fh,cal,test in _episodes(seed,181_000_000,120):
            for th in THRESHOLDS:
                methods=[("fast_only",.1),("mean_latency",.1),("quantile90",.1),("selected_quantile",chosen),("hierarchical_expected",.1)]
                for label,beta in methods:
                    method="quantile" if label in ("quantile90","selected_quantile") else label
                    r=_evaluate_episode(seed,case,mass,fh,cal,test,th,method,beta);r["method"]=label;rows.append(r);checks["harmful"]+=r["harmful"];checks["expired_commit"]+=int(r["accepted"] and r["deadline_miss"])
    if any(checks.values()):raise AssertionError(checks)
    _csv(out/"latency_cases.csv",rows);(out/"selection.json").write_text(json.dumps(selection,indent=2,allow_nan=False))
    summary=[]
    for method in ("fast_only","mean_latency","quantile90","selected_quantile","hierarchical_expected"):
        s=[r for r in rows if r["method"]==method]
        summary.append({"method":method,"rows":len(s),"started":sum(r["job"]!="none" for r in s),"deadline_misses":sum(r["deadline_miss"] for r in s),"accepted":sum(r["accepted"] for r in s),"harmful":sum(r["harmful"] for r in s),"mean_net_value":float(np.mean([r["net_value"] for r in s])),"mean_cost":float(np.mean([r["cost"] for r in s]))})
    result={"module":"operational_v6","config":{"seeds":list(map(int,seeds)),"betas":list(BETAS),"miss_penalty":MISS_PENALTY},"summary":summary,"selection":selection,"checks":checks,"elapsed_seconds":perf_counter()-start,"limitations":["Synthetic finite-law risk and Gaussian latency mechanisms.","Selected quantile is tuned on independent synthetic development episodes.","Actual completion is still checked against the pre-issued exact certificate."]}
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False));return result
