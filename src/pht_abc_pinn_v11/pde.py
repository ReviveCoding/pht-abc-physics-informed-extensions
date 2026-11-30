"""v11 experiment 6: tolerance- and continuity-dependent PDE operating map."""
from __future__ import annotations
from pathlib import Path
from time import perf_counter
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.utils.extmath import randomized_svd
from pht_abc_pinn_v8.pde import _grid,_forcing,_fit_surrogate,_predict,_features,_cert
from pht_abc_pinn_v9.pde import _sample,_random_truth,_step
from pht_abc_pinn_v10.pde import _trajectory,_pick
from .common import SEED_POOLS,csv_write,dump_json,aggregate,seed_all
TOLS=(1e-4,1e-5,1e-6,1e-7,1e-8,1e-9,1e-10,1e-12)
def _pod_fit(train,u,rank=10):
    mean=u.mean(1);U,S,Vt=randomized_svd(u-mean[:,None],n_components=rank,n_iter=3,random_state=73);basis=U;coef=(basis.T@(u-mean[:,None])).T;model=Ridge(alpha=1e-4).fit(_features(train),coef);return mean,basis,model
def _pod_predict(mean,basis,model,p):return mean[:,None]+basis@model.predict(_features(p)).T
def _sequential(n,seed):
    rng=np.random.default_rng(seed);base=_sample(1,seed,False)[0];z=[base]
    for _ in range(n-1):
        base=base+rng.normal(0,[.025,.025,.025,.04,.04,.04]);base[:3]=np.clip(base[:3],[.65,.15,.15],[1.35,1.55,1.9]);base[3:]=np.clip(base[3:],-1.2,1.4);z.append(base.copy())
    return np.asarray(z)
def run_experiment(output_dir,seeds=None):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);seed_all(71);t0=perf_counter();seeds=tuple(seeds or SEED_POOLS["confirmation"]);L,B,q,lam_min=_grid(128)
    train=np.vstack([_sample(30,150_000_000+s,False) for s in SEED_POOLS["training"]]);_,utrain,ct=_forcing(L,B,train);tf=perf_counter();coef=_fit_surrogate(train,ct);modal_offline=perf_counter()-tf;tf=perf_counter();podmean,podbasis,podmodel=_pod_fit(train,utrain,rank=10);pod_offline=perf_counter()-tf
    rows=[];checks={"qoi_bound_violations":0,"uncertified_stops":0,"linear_fallbacks":0};policy=[]
    for seed in seeds:
      for ci,cond in enumerate(("id","shift","random_field","sequential_path")):
        if cond=="sequential_path":pars=_sequential(3,151_000_000+seed)
        else:pars=_sample(2,151_000_000+seed*10+ci,cond!="id")
        if cond=="random_field":f,truth,_=_random_truth(L,B,pars,152_000_000+seed)
        else:f,truth,_=_forcing(L,B,pars)
        learned=_predict(B,coef,pars);pod=_pod_predict(podmean,podbasis,podmodel,pars);previous=np.zeros(L.shape[0])
        for j,p in enumerate(pars):
            d,mu,k=p[:3];fj=f[:,j];ut=truth[:,j];starts={"cold":np.zeros_like(ut),"learned":learned[:,j],"pod":pod[:,j],"previous":previous};trajectories={}
            for name,u0 in starts.items():
                tr,fb=_trajectory(L,u0,fj,d,mu,k,q,lam_min,maxiter=6);trajectories[name]=tr;checks["linear_fallbacks"]+=fb
            previous=trajectories["cold"][-1]["u"].copy()
            for tol in TOLS:
                for name,tr in trajectories.items():
                    rec,cert=_pick(tr,tol);z=rec["u"];qerr=float(abs(q@(z-ut)));ferr=float(np.linalg.norm(z-ut)/np.sqrt(len(z)));_,qb,_=_cert(L,z,fj,d,mu,k,q,lam_min)
                    if cert and qerr>qb+1e-10:checks["qoi_bound_violations"]+=1
                    if not cert:checks["uncertified_stops"]+=1
                    rows.append({"data_seed":seed,"condition":cond,"case":j,"method":f"{name}_qoi","qoi_tolerance":tol,"seconds":rec["seconds"],"newton_iterations":rec["newton"],"linear_iterations":rec["linear"],"qoi_abs_error":qerr,"qoi_bound":qb,"field_rmse":ferr,"certified":int(cert)})
    if checks["qoi_bound_violations"] or checks["linear_fallbacks"]:raise AssertionError(checks)
    agg=aggregate(rows,["condition","method","qoi_tolerance"],["seconds","newton_iterations","linear_iterations","qoi_abs_error","qoi_bound","field_rmse","certified"])
    for cond in ("id","shift","random_field","sequential_path"):
      for tol in TOLS:
        z=[r for r in agg if r["condition"]==cond and abs(r["qoi_tolerance"]-tol)<1e-20];best=min(z,key=lambda r:r["seconds"]);cold=next(r for r in z if r["method"]=="cold_qoi")
        policy.append({"condition":cond,"qoi_tolerance":tol,"selected_method":best["method"],"selected_seconds":best["seconds"],"cold_seconds":cold["seconds"],"speedup":cold["seconds"]/max(best["seconds"],1e-12)})
    csv_write(out/"cases.csv",rows);csv_write(out/"operating_map.csv",policy)
    result={"experiment":6,"name":"pde_operating_map","aggregate":agg,"operating_map":policy,"checks":checks,"offline_seconds":{"learned_modal":modal_offline,"pod":pod_offline},"elapsed_seconds":perf_counter()-t0,"limitations":["Manufactured 16,384-DOF monotone reaction-diffusion benchmark.","POD and learned modal starts use the same low-rank training family; random-field stress lies outside it.","Operating map is descriptive on declared regimes and tolerances."]}
    dump_json(out/"summary.json",result);return result
