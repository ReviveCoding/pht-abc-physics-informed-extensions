"""v9 sparse PDE: solver audit, preconditioned CG, random-field stress and QoI tolerance sweep."""
from __future__ import annotations
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg,spsolve,LinearOperator
from pht_abc_pinn_v8.pde import _grid,_features,_truth_coeff,_sample,_forcing,_fit_surrogate,_predict,_residual,_cert
from pht_abc_pinn_v9.common import SEED_POOLS,csv_write,dump_json,aggregate,decision_gap

TOLS=(1e-4,1e-6,1e-8,1e-10)

def _linear_solve(J,r,rtol=1e-8,maxiter=500):
    diag=np.maximum(J.diagonal(),1e-10);M=LinearOperator(J.shape,matvec=lambda x:x/diag);cnt=[0]
    def cb(_):cnt[0]+=1
    t=perf_counter();x,info=cg(J,-r,rtol=rtol,atol=0,maxiter=maxiter,M=M,callback=cb);secs=perf_counter()-t
    fallback=False;reason=""
    if info!=0 or not np.all(np.isfinite(x)):
        reason=f"cg_info_{info}";t=perf_counter();x=spsolve(J,-r);secs+=perf_counter()-t;fallback=True
    return x,cnt[0],fallback,reason,secs

def _step(L,u,f,d,mu,k):
    r=_residual(L,u,f,d,mu,k);J=d*L+sparse.diags(mu+3*k*u*u,format="csr");du,lin,fb,reason,lsecs=_linear_solve(J,r);return u+du,lin,fb,reason,lsecs,float(np.linalg.norm(r)/np.sqrt(len(r)))

def _solve(L,u0,f,d,mu,k,tol=1e-10,maxiter=12):
    u=u0.copy();nit=0;lit=0;fallbacks=0;diag=[]
    for it in range(maxiter):
        r=_residual(L,u,f,d,mu,k);rr=float(np.linalg.norm(r)/np.sqrt(len(r)))
        if rr<=tol:break
        u,li,fb,reason,lsecs,before=_step(L,u,f,d,mu,k);nit+=1;lit+=li;fallbacks+=int(fb);diag.append({"step":it,"residual_before":before,"linear_iterations":li,"fallback":int(fb),"fallback_reason":reason,"linear_seconds":lsecs})
    return u,nit,lit,fallbacks,diag

def _random_truth(L,B,p,seed):
    f,u,c=_forcing(L,B,p);rng=np.random.default_rng(seed);n=int(round(np.sqrt(L.shape[0])));x=np.arange(1,n+1)/(n+1);X,Y=np.meshgrid(x,x,indexing="ij")
    for j,pp in enumerate(p):
        z=.018*np.sin(5*np.pi*X)*np.sin(4*np.pi*Y)+.012*np.sin(6*np.pi*X)*np.sin(3*np.pi*Y)
        z*=rng.uniform(.7,1.3);z=z.ravel();u[:,j]+=z;d,mu,k=pp[:3];f[:,j]=d*(L@u[:,j])+mu*u[:,j]+k*u[:,j]**3
    return f,u,c

def run_experiment(output_dir,seeds=None):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);seeds=tuple(seeds or SEED_POOLS["confirmation"]);start=perf_counter();L,B,q,lam_min=_grid(128)
    train=np.vstack([_sample(30,95_000_000+s,False) for s in SEED_POOLS["base_training"]]);_,_,coef_truth=_forcing(L,B,train);t=perf_counter();coef=_fit_surrogate(train,coef_truth);offline=perf_counter()-t
    rows=[];diagrows=[];gaps=[];checks={"qoi_bound_violations":0,"uncertified_stops":0,"linear_fallbacks":0}
    for seed in seeds:
        for ci,cond in enumerate(("id","shift","random_field")):
            pars=_sample(2,96_000_000+seed*10+ci,cond!="id")
            if cond=="random_field":f,truth,_=_random_truth(L,B,pars,97_000_000+seed)
            else:f,truth,_=_forcing(L,B,pars)
            guess=_predict(B,coef,pars)
            for j,p in enumerate(pars):
                d,mu,k=p[:3];fj=f[:,j];ut=truth[:,j];u0=np.zeros_like(ut);ug=guess[:,j]
                methods={}
                t=perf_counter();cold,nit,lit,fb,dg=_solve(L,u0,fj,d,mu,k);methods["cold_newton"]=(cold,perf_counter()-t,nit,lit,True);checks["linear_fallbacks"]+=fb
                for x in dg:diagrows.append({"data_seed":seed,"condition":cond,"case":j,"method":"cold_newton",**x})
                t=perf_counter();warm,nit,lit,fb,dg=_solve(L,ug,fj,d,mu,k);methods["warm_newton"]=(warm,perf_counter()-t,nit,lit,True);checks["linear_fallbacks"]+=fb
                for x in dg:diagrows.append({"data_seed":seed,"condition":cond,"case":j,"method":"warm_newton",**x})
                # anytime for each QoI tolerance
                for tol in TOLS:
                    t=perf_counter();u=ug.copy();nit=0;lit=0;cert=False
                    for it in range(10):
                        eb,qb,res=_cert(L,u,fj,d,mu,k,q,lam_min)
                        if qb<=tol:cert=True;break
                        u,li,fb,reason,lsecs,before=_step(L,u,fj,d,mu,k);nit+=1;lit+=li;checks["linear_fallbacks"]+=int(fb);diagrows.append({"data_seed":seed,"condition":cond,"case":j,"method":f"anytime_{tol:g}","step":it,"residual_before":before,"linear_iterations":li,"fallback":int(fb),"fallback_reason":reason,"linear_seconds":lsecs})
                    eb,qb,res=_cert(L,u,fj,d,mu,k,q,lam_min);cert=cert or qb<=tol+1e-14
                    methods[f"anytime_{tol:g}"]=(u,perf_counter()-t,nit,lit,cert)
                methods["surrogate_only"]=(ug,0.,0,0,False)
                qerrs=[]
                for name,(z,secs,iters,lins,cert) in methods.items():
                    ferr=float(np.linalg.norm(z-ut)/np.sqrt(len(z)));qerr=float(abs(q@(z-ut)));eb,qb,res=_cert(L,z,fj,d,mu,k,q,lam_min);tol=float(name.split('_',1)[1]) if name.startswith("anytime_") else None
                    if cert and qerr>qb+1e-10:checks["qoi_bound_violations"]+=1
                    if name.startswith("anytime_") and not cert:checks["uncertified_stops"]+=1
                    rows.append({"data_seed":seed,"condition":cond,"case":j,"method":name,"qoi_tolerance":tol,"field_rmse":ferr,"qoi_abs_error":qerr,"qoi_bound":qb,"residual_rmse":res,"seconds":secs,"newton_iterations":iters,"linear_iterations":lins,"certified":int(cert)})
                    qerrs.append(qerr)
                target=methods["anytime_1e-06"]
                gaps.append({"data_seed":seed,"condition":cond,"case":j,**decision_gap([abs(q@(cold-ut))],[abs(q@(target[0]-ut))],[min(qerrs)],methods["cold_newton"][1],target[1])})
    if checks["qoi_bound_violations"] or checks["uncertified_stops"]:raise AssertionError(checks)
    csv_write(out/'pde_cases.csv',rows);csv_write(out/'solver_diagnostics.csv',diagrows);csv_write(out/'gap_audit.csv',gaps)
    agg=aggregate(rows,["condition","method"],["field_rmse","qoi_abs_error","qoi_bound","seconds","newton_iterations","linear_iterations","certified"])
    result={"module":"pde_v9","config":{"grid":128,"dof":16384,"tolerances":list(TOLS),"cases":len(seeds)*6},"aggregate":agg,"checks":checks,"gaps":gaps,"offline_training_seconds":offline,"elapsed_seconds":perf_counter()-start,"limitations":["Manufactured monotone reaction-diffusion with low-rank training family plus a fixed high-mode stress field.","Jacobi-preconditioned CG with sparse-direct fallback, not a production AMG implementation.","Discrete QoI certificate applies to the declared finite-dimensional operator."]}
    dump_json(out/'summary.json',result);return result
