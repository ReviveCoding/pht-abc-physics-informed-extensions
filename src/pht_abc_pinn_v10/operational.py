"""v10 operational latency-policy benchmark with final expiry recheck."""
from __future__ import annotations
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.stats import beta as beta_dist
from pht_abc_pinn_v8.operational import _episodes,_eval,JOBS,THRESHOLDS
from pht_abc_pinn_v10.common import SEED_POOLS,csv_write,dump_json
BETAS=(.05,.1,.2);SLA=.02
def _ucb(k,n,alpha=.05):
    if n<=0 or k>=n:return 1.
    return float(beta_dist.ppf(1-alpha,k+1,n-k))
def run_experiment(output_dir,seeds=None):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);seeds=tuple(seeds or SEED_POOLS["confirmation"]);t0=perf_counter();rows=[];checks={"harmful":0,"expired_commit":0};selection=[];dev=[]
    for s in SEED_POOLS["development"]:dev.extend(_episodes(s,135_000_000,120))
    groups=sorted(set(ep[1] for ep in dev));chosen={}
    for g in groups:
        eps=[ep for ep in dev if ep[1]==g];grid=[]
        for b in BETAS:
            rr=[]
            for case,gg,mass,fh,cal,test in eps:
                for th in THRESHOLDS:rr.append(_eval(0,case,g,mass,fh,cal,test,th,"dev","quantile",None,b))
            st=sum(r["job"]!="none" for r in rr);mi=sum(r["deadline_miss"] for r in rr);grid.append({"beta":b,"started":st,"miss":mi,"miss_rate":mi/max(1,st),"miss_ucb95":_ucb(mi,st),"mean_net":float(np.mean([r["net_value"] for r in rr])),"mean_cost":float(np.mean([r["cost"] for r in rr])),"feasible":_ucb(mi,st)<=SLA})
        feasible=[x for x in grid if x["feasible"]];pick=max(feasible,key=lambda x:(x["mean_net"],-x["mean_cost"])) if feasible else min(grid,key=lambda x:(x["miss_ucb95"],-x["mean_net"]));chosen[g]=pick["beta"];selection.append({"group":"|".join(g),"selected_beta":pick["beta"],"grid":grid})
    for seed in seeds:
        for case,g,mass,fh,cal,test in _episodes(seed,136_000_000,100):
            beta=chosen.get(g,.05)
            for th in THRESHOLDS:
                for label,method,b in (("fast_only","fast_only",.1),("mean","mean",.1),("q80","quantile",.2),("q90","quantile",.1),("q95","quantile",.05),("ucb_sla","quantile",beta)):
                    r=_eval(seed,case,g,mass,fh,cal,test,th,label,method,None,b);rows.append(r);checks["harmful"]+=r["harmful"];checks["expired_commit"]+=int(r["accepted"] and r["deadline_miss"])
    if any(checks.values()):raise AssertionError(checks)
    csv_write(out/"latency_cases.csv",rows);dump_json(out/"selection.json",selection);summary=[];audit=[]
    for method in ("fast_only","mean","q80","q90","q95","ucb_sla"):
        s=[r for r in rows if r["method"]==method];st=sum(r["job"]!="none" for r in s);mi=sum(r["deadline_miss"] for r in s);summary.append({"method":method,"rows":len(s),"started":st,"deadline_misses":mi,"miss_rate_started":mi/max(1,st),"miss_ucb95":_ucb(mi,st),"accepted":sum(r["accepted"] for r in s),"harmful":sum(r["harmful"] for r in s),"mean_net_value":float(np.mean([r["net_value"] for r in s])),"mean_cost":float(np.mean([r["cost"] for r in s]))})
        for g in sorted(set(r["group"] for r in s)):
            z=[r for r in s if r["group"]==g];stg=sum(r["job"]!="none" for r in z);mig=sum(r["deadline_miss"] for r in z);audit.append({"method":method,"group":g,"started":stg,"misses":mig,"miss_rate":mig/max(1,stg),"miss_ucb95":_ucb(mig,stg),"mean_net":float(np.mean([r["net_value"] for r in z]))})
    csv_write(out/"group_sla_audit.csv",audit);result={"module":"operational_v10","summary":summary,"group_audit":audit,"selection":selection,"checks":checks,"elapsed_seconds":perf_counter()-t0,"limitations":["Synthetic finite-law risk and Gaussian group latency.","Group-level UCBs may remain wide for small groups.","Actual completion is always rechecked against the pre-issued expiry certificate."]};dump_json(out/"summary.json",result);return result
