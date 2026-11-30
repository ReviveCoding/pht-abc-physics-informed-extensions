"""v7 operational SLA routing with group-conditional latency calibration."""
from __future__ import annotations
from fractions import Fraction as Q
from pathlib import Path
from time import perf_counter
import json
import numpy as np

from pht_abc_pinn_v3.operational import DecisionSnapshot,validate_completion,finite_event_mass,conditional_remaining_risk
from pht_abc_pinn_v4.operational import _largest_certificate
from pht_abc_pinn_v5.operational import _upper_quantile,HORIZON,THRESHOLDS,GRID,JOBS
from pht_abc_pinn_v7.common import csv_write,dump_json

BETAS=(.05,.1,.2);SLA_MISS=.02


def _group(case):
    hardware="slow_hw" if case%3==0 else "fast_hw";load="high" if case%4 in (0,1) else "low";size="large" if case%5 in (0,1) else "small";cache="cold" if case%7==0 else "warm"
    return (hardware,load,size,cache)


def _latency_spec(job,group):
    hw,load,size,cache=group;spec=JOBS[job];mult=1.
    mult*=1.35 if hw=="slow_hw" else .9;mult*=1.25 if load=="high" else .9;mult*=1.3 if size=="large" else .85;mult*=1.25 if cache=="cold" else .9
    return spec["loc"]*mult,spec["scale"]*(1+.25*(load=="high")+.2*(cache=="cold"))


def _episodes(seed,offset,n_cases):
    rng=np.random.default_rng(offset+seed);episodes=[]
    for case in range(n_cases):
        times=rng.integers(1,3001,48);weights=rng.integers(1,21,48);z=int(weights.sum());mass=lambda t:finite_event_mass(times,weights,t)/z;fh=mass(HORIZON);g=_group(case)
        cal={};test={}
        for name in JOBS:
            loc,scale=_latency_spec(name,g);cal[name]=np.maximum(.05,rng.normal(loc,scale,59));test[name]=float(max(.05,rng.normal(loc,scale)))
        episodes.append((case,g,mass,fh,cal,test))
    return episodes


def _route(cal,expiry,method,beta=.1):
    if expiry<=0:return None
    if method=="fast_only":return "fast" if np.mean(cal["fast"])<=expiry else None
    if method=="mean":
        elig=[n for n in JOBS if np.mean(cal[n])<=expiry]
    else:
        elig=[n for n in JOBS if _upper_quantile(cal[n],beta)<=expiry]
    return max(elig,key=lambda n:JOBS[n]["gain"]-JOBS[n]["cost"]) if elig else None


def _eval(seed,case,group,mass,fh,cal,test,threshold,method,beta=.1):
    snap=DecisionSnapshot(f"v7-{seed}-{case}-{threshold}","history","plan",HORIZON,threshold);cert=_largest_certificate(snap,fh,mass,GRID);expiry=0. if cert is None else float(cert.deadline);job=_route(cal,expiry,method,beta);lat=None if job is None else test[job];result={"accepted":False}
    if job is not None:result=validate_completion(cert,snap,lat)
    risk=conditional_remaining_risk(fh,mass(lat if lat is not None else 0.));beneficial=risk>Q(threshold);accepted=bool(result["accepted"] and beneficial);harmful=bool(result["accepted"] and not beneficial);cost=0 if job is None else JOBS[job]["cost"];gain=0 if job is None else (JOBS[job]["gain"] if accepted else 0.)
    return {"data_seed":seed,"case":case,"group":"|".join(group),"threshold":threshold,"method":method,"beta":beta if method=="quantile" else None,"job":job or "none","expiry":expiry,"latency":lat,"deadline_miss":int(job is not None and lat>expiry),"accepted":int(accepted),"harmful":int(harmful),"net_value":gain-cost,"cost":cost}


def run_experiment(output_dir,seeds):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);rows=[];selection=[];checks={"harmful":0,"expired_commit":0};start=perf_counter()
    for seed in seeds:
        dev=_episodes(seed,280_000_000,180);groups=sorted(set(g for _,g,_,_,_,_ in dev));chosen={}
        for g in groups:
            cand=[]
            for beta in BETAS:
                rr=[]
                for case,gg,mass,fh,cal,test in dev:
                    if gg!=g:continue
                    for th in THRESHOLDS:rr.append(_eval(seed,case,g,mass,fh,cal,test,th,"quantile",beta))
                miss=np.mean([r["deadline_miss"] for r in rr]) if rr else 1.;net=np.mean([r["net_value"] for r in rr]) if rr else -1.;feasible=miss<=SLA_MISS
                cand.append({"beta":beta,"miss":float(miss),"mean_net":float(net),"feasible":bool(feasible)})
            feasible=[c for c in cand if c["feasible"]];pick=max(feasible or cand,key=lambda c:(c["feasible"],c["mean_net"],-c["miss"]));chosen[g]=pick["beta"];selection.append({"data_seed":seed,"group":"|".join(g),"selected_beta":pick["beta"],"grid":cand})
        for case,g,mass,fh,cal,test in _episodes(seed,281_000_000,180):
            for th in THRESHOLDS:
                methods=[("fast_only","fast_only",.1),("mean","mean",.1),("q80","quantile",.2),("q90","quantile",.1),("q95","quantile",.05),("sla_selected","quantile",chosen[g])]
                for label,method,beta in methods:
                    r=_eval(seed,case,g,mass,fh,cal,test,th,method,beta);r["method"]=label;rows.append(r);checks["harmful"]+=r["harmful"];checks["expired_commit"]+=int(r["accepted"] and r["deadline_miss"])
    if any(checks.values()):raise AssertionError(checks)
    csv_write(out/"latency_cases.csv",rows);dump_json(out/"selection.json",selection)
    summary=[]
    for method in ("fast_only","mean","q80","q90","q95","sla_selected"):
        s=[r for r in rows if r["method"]==method];started=sum(r["job"]!="none" for r in s);summary.append({"method":method,"rows":len(s),"started":started,"deadline_misses":sum(r["deadline_miss"] for r in s),"miss_rate_started":float(sum(r["deadline_miss"] for r in s)/max(1,started)),"accepted":sum(r["accepted"] for r in s),"harmful":sum(r["harmful"] for r in s),"mean_net_value":float(np.mean([r["net_value"] for r in s])),"mean_cost":float(np.mean([r["cost"] for r in s]))})
    # Group-level SLA audit.
    group_audit=[]
    for method in ("mean","q80","q90","q95","sla_selected"):
        for g in sorted(set(r["group"] for r in rows)):
            s=[r for r in rows if r["method"]==method and r["group"]==g];started=sum(r["job"]!="none" for r in s);group_audit.append({"method":method,"group":g,"started":started,"miss_rate":float(sum(r["deadline_miss"] for r in s)/max(1,started)),"mean_net":float(np.mean([r["net_value"] for r in s]))})
    csv_write(out/"group_sla_audit.csv",group_audit)
    result={"module":"operational_v7","config":{"betas":list(BETAS),"sla_miss":SLA_MISS},"summary":summary,"group_audit":group_audit,"selection":selection,"checks":checks,"elapsed_seconds":perf_counter()-start,"limitations":["Synthetic finite-law risk and group-dependent Gaussian latency mechanisms.","Group quantiles are selected on independent synthetic development episodes.","Actual completion is always rechecked against the pre-issued certificate."]}
    dump_json(out/"summary.json",result);return result
