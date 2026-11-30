"""v9 operational: one-sided miss-UCB constrained group routing with final expiry check."""
from __future__ import annotations
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.stats import beta as beta_dist
from pht_abc_pinn_v8.operational import _episodes,_build_latency_tables,_eval,JOBS,THRESHOLDS
from pht_abc_pinn_v9.common import SEED_POOLS,csv_write,dump_json

BETAS=(.05,.1,.2);SLA=.02

def _ucb(k,n,alpha=.05):
    if n<=0:return 1.
    if k>=n:return 1.
    return float(beta_dist.ppf(1-alpha,k+1,n-k))

def _route_quantile(expiry,g,cal,beta):
    from pht_abc_pinn_v5.operational import _upper_quantile
    if expiry<=0:return None
    eligible=[j for j in JOBS if _upper_quantile(cal[j],beta)<=expiry]
    return max(eligible,key=lambda j:JOBS[j]["gain"]-JOBS[j]["cost"]) if eligible else None

def run_experiment(output_dir,seeds=None):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);seeds=tuple(seeds or SEED_POOLS["confirmation"]);start=perf_counter();rows=[];checks={"harmful":0,"expired_commit":0};selection=[]
    dev=[]
    for s in SEED_POOLS["development"]:dev.extend(_episodes(s,101_000_000,120))
    groups=sorted(set(ep[1] for ep in dev));chosen={}
    # Evaluate beta policies per group using exact development completion and one-sided miss UCB.
    for g in groups:
        eps=[ep for ep in dev if ep[1]==g];grid=[]
        for b in BETAS:
            rr=[]
            for case,gg,mass,fh,cal,test in eps:
                for th in THRESHOLDS:
                    # reuse v8 evaluation with ordinary quantile method
                    rr.append(_eval(0,case,g,mass,fh,cal,test,th,"dev","quantile",None,b))
            started=sum(r["job"]!="none" for r in rr);miss=sum(r["deadline_miss"] for r in rr);ucb=_ucb(miss,started);net=float(np.mean([r["net_value"] for r in rr]));cost=float(np.mean([r["cost"] for r in rr]));grid.append({"beta":b,"started":started,"miss":miss,"miss_rate":miss/max(1,started),"miss_ucb95":ucb,"mean_net":net,"mean_cost":cost,"feasible":ucb<=SLA})
        feasible=[x for x in grid if x["feasible"]]
        pick=max(feasible,key=lambda x:(x["mean_net"],-x["mean_cost"])) if feasible else min(grid,key=lambda x:(x["miss_ucb95"],-x["mean_net"]))
        chosen[g]=pick["beta"];selection.append({"group":"|".join(g),"selected_beta":pick["beta"],"grid":grid,"development_episodes":len(eps)})
    for seed in seeds:
        for case,g,mass,fh,cal,test in _episodes(seed,102_000_000,100):
            beta=chosen.get(g,.05)
            for th in THRESHOLDS:
                specs=[("fast_only","fast_only",.1),("mean","mean",.1),("q80","quantile",.2),("q90","quantile",.1),("q95","quantile",.05),("ucb_sla","quantile",beta)]
                for label,method,b in specs:
                    r=_eval(seed,case,g,mass,fh,cal,test,th,label,method,None,b);rows.append(r);checks["harmful"]+=r["harmful"];checks["expired_commit"]+=int(r["accepted"] and r["deadline_miss"])
    if any(checks.values()):raise AssertionError(checks)
    csv_write(out/'latency_cases.csv',rows);dump_json(out/'selection.json',selection)
    summary=[];audit=[]
    for method in ("fast_only","mean","q80","q90","q95","ucb_sla"):
        s=[r for r in rows if r["method"]==method];started=sum(r["job"]!="none" for r in s);miss=sum(r["deadline_miss"] for r in s);summary.append({"method":method,"rows":len(s),"started":started,"deadline_misses":miss,"miss_rate_started":miss/max(1,started),"miss_ucb95":_ucb(miss,started),"accepted":sum(r["accepted"] for r in s),"harmful":sum(r["harmful"] for r in s),"mean_net_value":float(np.mean([r["net_value"] for r in s])),"mean_cost":float(np.mean([r["cost"] for r in s]))})
        for g in sorted(set(r["group"] for r in s)):
            z=[r for r in s if r["group"]==g];st=sum(r["job"]!="none" for r in z);mi=sum(r["deadline_miss"] for r in z);audit.append({"method":method,"group":g,"started":st,"misses":mi,"miss_rate":mi/max(1,st),"miss_ucb95":_ucb(mi,st),"mean_net":float(np.mean([r["net_value"] for r in z]))})
    csv_write(out/'group_sla_audit.csv',audit)
    result={"module":"operational_v9","config":{"betas":list(BETAS),"sla_miss":SLA},"summary":summary,"group_audit":audit,"selection":selection,"checks":checks,"elapsed_seconds":perf_counter()-start,"limitations":["Synthetic finite-law risk and Gaussian group latency.","UCB route selection uses finite development episodes and may fallback to the most conservative available beta when no group meets the 2% UCB.","Actual completion is always rechecked against the pre-issued expiry certificate."]}
    dump_json(out/'summary.json',result);return result
