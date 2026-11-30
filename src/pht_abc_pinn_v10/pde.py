"""v10 PDE fair factorial using shared Newton trajectories for all QoI tolerances."""
from __future__ import annotations
from pathlib import Path
from time import perf_counter
import numpy as np
from pht_abc_pinn_v8.pde import _grid,_forcing,_fit_surrogate,_predict,_cert
from pht_abc_pinn_v9.pde import _sample,_random_truth,_step
from pht_abc_pinn_v10.common import SEED_POOLS,csv_write,dump_json,aggregate
TOLS=(1e-4,1e-6,1e-8,1e-10)
def _trajectory(L,u0,f,d,mu,k,q,lam_min,maxiter=12,res_tol=1e-10):
    u=u0.copy();records=[];cum=0.;lit=0;fallbacks=0
    for it in range(maxiter+1):
        eb,qb,res=_cert(L,u,f,d,mu,k,q,lam_min);records.append({"u":u.copy(),"seconds":cum,"newton":it,"linear":lit,"qbound":qb,"residual":res})
        if res<=res_tol or it==maxiter:break
        t=perf_counter();u,li,fb,_,_,_=_step(L,u,f,d,mu,k);cum+=perf_counter()-t;lit+=li;fallbacks+=int(fb)
    return records,fallbacks
def _pick(records,tol):
    for r in records:
        if r["qbound"]<=tol:return r,True
    return records[-1],False
def run_experiment(output_dir,seeds=None):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);t0=perf_counter();seeds=tuple(seeds or SEED_POOLS["confirmation"]);L,B,q,lam_min=_grid(128);train=np.vstack([_sample(30,130_000_000+s,False) for s in SEED_POOLS["training"]]);_,_,ct=_forcing(L,B,train);tf=perf_counter();coef=_fit_surrogate(train,ct);offline=perf_counter()-tf;rows=[];checks={"qoi_bound_violations":0,"uncertified_stops":0,"linear_fallbacks":0}
    for seed in seeds:
        for ci,cond in enumerate(("id","shift","random_field")):
            pars=_sample(2,131_000_000+seed*10+ci,cond!="id")
            if cond=="random_field":f,truth,_=_random_truth(L,B,pars,132_000_000+seed)
            else:f,truth,_=_forcing(L,B,pars)
            guess=_predict(B,coef,pars);previous=np.zeros(L.shape[0])
            for j,p in enumerate(pars):
                d,mu,k=p[:3];fj=f[:,j];ut=truth[:,j];zero=np.zeros_like(ut);warm=guess[:,j];cold_tr,fb=_trajectory(L,zero,fj,d,mu,k,q,lam_min);checks["linear_fallbacks"]+=fb;warm_tr,fb=_trajectory(L,warm,fj,d,mu,k,q,lam_min);checks["linear_fallbacks"]+=fb;prev_tr,fb=_trajectory(L,previous,fj,d,mu,k,q,lam_min);checks["linear_fallbacks"]+=fb;methods={"cold_full":(cold_tr[-1],True,None),"warm_full":(warm_tr[-1],True,None),"surrogate_only":(warm_tr[0],False,None)}
                for tol in TOLS:
                    for nm,tr in (("cold_qoi",cold_tr),("warm_qoi",warm_tr),("previous_query_qoi",prev_tr)):
                        rec,cert=_pick(tr,tol);methods[f"{nm}_{tol:g}"]=(rec,cert,tol)
                previous=cold_tr[-1]["u"].copy()
                for name,(rec,cert,tol) in methods.items():
                    z=rec["u"];ferr=float(np.linalg.norm(z-ut)/np.sqrt(len(z)));qerr=float(abs(q@(z-ut)));_,qb,res=_cert(L,z,fj,d,mu,k,q,lam_min)
                    if cert and qerr>qb+1e-10:checks["qoi_bound_violations"]+=1
                    if "_qoi_" in name and not cert:checks["uncertified_stops"]+=1
                    rows.append({"data_seed":seed,"condition":cond,"case":j,"method":name,"qoi_tolerance":tol,"field_rmse":ferr,"qoi_abs_error":qerr,"qoi_bound":qb,"seconds":rec["seconds"],"newton_iterations":rec["newton"],"linear_iterations":rec["linear"],"certified":int(cert)})
    if any(checks.values()):raise AssertionError(checks)
    csv_write(out/"cases.csv",rows);agg=aggregate(rows,["condition","method"],["field_rmse","qoi_abs_error","qoi_bound","seconds","newton_iterations","linear_iterations","certified"]);result={"module":"pde_v10","aggregate":agg,"checks":checks,"offline_training_seconds":offline,"elapsed_seconds":perf_counter()-t0,"limitations":["Manufactured 16,384-DOF reaction-diffusion benchmark.","Cold and warm methods use the same QoI certificate stopping rule in the primary factorial.","Previous-query warm start uses the previous fully solved query and is a sequential-workload baseline."]};dump_json(out/"summary.json",result);return result
