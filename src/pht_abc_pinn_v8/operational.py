"""v8 operational: group-shrunk SLA latency quantiles plus final expiry recheck."""
from __future__ import annotations
from fractions import Fraction as Q
from pathlib import Path
from time import perf_counter
import numpy as np
from pht_abc_pinn_v3.operational import DecisionSnapshot,validate_completion,finite_event_mass,conditional_remaining_risk
from pht_abc_pinn_v4.operational import _largest_certificate
from pht_abc_pinn_v5.operational import _upper_quantile,HORIZON,THRESHOLDS,GRID,JOBS
from pht_abc_pinn_v7.operational import _group,_latency_spec
from pht_abc_pinn_v8.common import SEED_POOLS,csv_write,dump_json

BETAS=(.05,.1,.2);SLA=.02;SHRINK_K=80.

def _episodes(seed,offset,n):
    rng=np.random.default_rng(offset+seed);out=[]
    for case in range(n):
        times=rng.integers(1,3001,48);weights=rng.integers(1,21,48);z=int(weights.sum());mass=lambda t:finite_event_mass(times,weights,t)/z;fh=mass(HORIZON);g=_group(case);cal={};test={}
        for name in JOBS:
            loc,scale=_latency_spec(name,g);cal[name]=np.maximum(.05,rng.normal(loc,scale,39));test[name]=float(max(.05,rng.normal(loc,scale)))
        out.append((case,g,mass,fh,cal,test))
    return out

def _parent(g):return (g[0],g[1],"all_size","all_cache")

def _build_latency_tables(episodes):
    global_data={j:[] for j in JOBS};group_data={};parent_data={}
    for _,g,_,_,cal,_ in episodes:
        group_data.setdefault(g,{j:[] for j in JOBS});parent_data.setdefault(_parent(g),{j:[] for j in JOBS})
        for j in JOBS:
            vals=list(map(float,cal[j]));global_data[j].extend(vals);group_data[g][j].extend(vals);parent_data[_parent(g)][j].extend(vals)
    return global_data,group_data,parent_data

def _shrunk_q(job,g,beta,tables):
    global_data,group_data,parent_data=tables;gv=np.asarray(group_data.get(g,{}).get(job,[]),float);pv=np.asarray(parent_data.get(_parent(g),{}).get(job,[]),float);gl=np.asarray(global_data[job],float)
    qg=_upper_quantile(gv,beta) if len(gv) else _upper_quantile(gl,beta);qp=_upper_quantile(pv,beta) if len(pv) else _upper_quantile(gl,beta);q0=_upper_quantile(gl,beta)
    lam=len(gv)/(len(gv)+SHRINK_K);lamp=len(pv)/(len(pv)+2*SHRINK_K)
    return float(lam*qg+(1-lam)*(lamp*qp+(1-lamp)*q0))

def _route(expiry,g,method,cal,tables,beta=.1):
    if expiry<=0:return None
    if method=="fast_only":return "fast" if np.mean(cal["fast"])<=expiry else None
    if method=="mean":eligible=[j for j in JOBS if np.mean(cal[j])<=expiry]
    elif method=="shrunk":eligible=[j for j in JOBS if _shrunk_q(j,g,beta,tables)<=expiry]
    else:eligible=[j for j in JOBS if _upper_quantile(cal[j],beta)<=expiry]
    return max(eligible,key=lambda j:JOBS[j]["gain"]-JOBS[j]["cost"]) if eligible else None

def _eval(seed,case,g,mass,fh,cal,test,threshold,label,method,tables,beta=.1):
    snap=DecisionSnapshot(f"v8-{seed}-{case}-{threshold}","history","plan",HORIZON,threshold);cert=_largest_certificate(snap,fh,mass,GRID);expiry=0. if cert is None else float(cert.deadline);job=_route(expiry,g,method,cal,tables,beta);lat=None if job is None else test[job];res={"accepted":False}
    if job is not None:res=validate_completion(cert,snap,lat)
    fd=mass(lat if lat is not None else 0.)
    risk=Q(0) if fd>=fh or fd>=1 else conditional_remaining_risk(fh,fd)
    beneficial=risk>Q(threshold);accepted=bool(res["accepted"] and beneficial);harmful=bool(res["accepted"] and not beneficial);cost=0 if job is None else JOBS[job]["cost"];gain=0 if job is None else (JOBS[job]["gain"] if accepted else 0.)
    return {"data_seed":seed,"case":case,"group":"|".join(g),"threshold":threshold,"method":label,"beta":beta if method in ("quantile","shrunk") else None,"job":job or "none","expiry":expiry,"latency":lat,"deadline_miss":int(job is not None and lat>expiry),"accepted":int(accepted),"harmful":int(harmful),"net_value":gain-cost,"cost":cost}

def run_experiment(output_dir,seeds=None):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);seeds=tuple(seeds or SEED_POOLS["final_confirmation"]);start=perf_counter();rows=[];selection=[];checks={"harmful":0,"expired_commit":0}
    # Shared development latency table from independent seeds.
    dev=[]
    for s in SEED_POOLS["selector_development"]:dev.extend(_episodes(s,70_000_000,72))
    tables=_build_latency_tables(dev);by_group={}
    for ep in dev:by_group.setdefault(ep[1],[]).append(ep)
    groups=sorted(by_group);chosen={}
    for g in groups:
        grid=[];episodes_g=by_group[g]
        for beta in BETAS:
            rr=[]
            for case,gg,mass,fh,cal,test in episodes_g:
                for th in THRESHOLDS:rr.append(_eval(0,case,g,mass,fh,cal,test,th,"x","shrunk",tables,beta))
            started=sum(r["job"]!="none" for r in rr);miss=sum(r["deadline_miss"] for r in rr)/max(1,started);net=float(np.mean([r["net_value"] for r in rr]));grid.append({"beta":beta,"miss":miss,"net":net,"feasible":miss<=SLA})
        feasible=[x for x in grid if x["feasible"]];pick=max(feasible or grid,key=lambda x:(x["feasible"],x["net"],-x["miss"]));chosen[g]=pick["beta"];selection.append({"group":"|".join(g),"selected_beta":pick["beta"],"grid":grid,"development_episodes":len(episodes_g)})
    for seed in seeds:
        for case,g,mass,fh,cal,test in _episodes(seed,71_000_000,90):
            beta=chosen.get(g,.1)
            for th in THRESHOLDS:
                specs=[("fast_only","fast_only",.1),("mean","mean",.1),("q80","quantile",.2),("q90","quantile",.1),("q95","quantile",.05),("group_shrunk_sla","shrunk",beta)]
                for label,method,b in specs:
                    r=_eval(seed,case,g,mass,fh,cal,test,th,label,method,tables,b);rows.append(r);checks["harmful"]+=r["harmful"];checks["expired_commit"]+=int(r["accepted"] and r["deadline_miss"])
    if any(checks.values()):raise AssertionError(checks)
    csv_write(out/"latency_cases.csv",rows);dump_json(out/"selection.json",selection)
    summary=[]
    for method in ("fast_only","mean","q80","q90","q95","group_shrunk_sla"):
        s=[r for r in rows if r["method"]==method];started=sum(r["job"]!="none" for r in s);summary.append({"method":method,"rows":len(s),"started":started,"deadline_misses":sum(r["deadline_miss"] for r in s),"miss_rate_started":float(sum(r["deadline_miss"] for r in s)/max(1,started)),"accepted":sum(r["accepted"] for r in s),"harmful":sum(r["harmful"] for r in s),"mean_net_value":float(np.mean([r["net_value"] for r in s])),"mean_cost":float(np.mean([r["cost"] for r in s]))})
    audit=[]
    for method in ("mean","q80","q90","q95","group_shrunk_sla"):
        for g in sorted(set(r["group"] for r in rows)):
            s=[r for r in rows if r["method"]==method and r["group"]==g];started=sum(r["job"]!="none" for r in s);audit.append({"method":method,"group":g,"started":started,"miss_rate":float(sum(r["deadline_miss"] for r in s)/max(1,started)),"mean_net":float(np.mean([r["net_value"] for r in s]))})
    csv_write(out/"group_sla_audit.csv",audit)
    result={"module":"operational_v8","config":{"betas":list(BETAS),"sla_miss":SLA,"shrink_k":SHRINK_K},"summary":summary,"group_audit":audit,"selection":selection,"checks":checks,"elapsed_seconds":perf_counter()-start,"limitations":["Synthetic finite-law risk and Gaussian group latency.","Latency group definitions are declared and observed; unknown hardware drift is not covered.","Actual completion is always rechecked against the pre-issued expiry certificate."]}
    dump_json(out/"summary.json",result);return result
