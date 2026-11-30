"""v8 sparse PDE: learned warm start and absolute QoI-certified anytime Newton-CG."""
from __future__ import annotations
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg, spsolve, LinearOperator
from pht_abc_pinn_v8.common import SEED_POOLS,csv_write,dump_json,aggregate,decision_gap


def _grid(n=128):
    h=1/(n+1);x=np.arange(1,n+1)*h;X,Y=np.meshgrid(x,x,indexing="ij")
    T=sparse.diags([-np.ones(n-1),2*np.ones(n),-np.ones(n-1)],[-1,0,1],format="csr")/h**2
    L=(sparse.kron(sparse.eye(n),T)+sparse.kron(T,sparse.eye(n))).tocsr()
    pairs=((1,1),(1,2),(2,1),(2,2),(1,3),(3,1),(2,3),(3,2),(3,3),(1,4))
    B=[]
    for k,l in pairs:
        z=np.sin(k*np.pi*X)*np.sin(l*np.pi*Y);B.append(z.ravel())
    B=np.column_stack(B);B/=np.sqrt(np.sum(B*B,axis=0,keepdims=True))
    mask=((X>.4)&(X<.6)&(Y>.4)&(Y<.6)).ravel();q=np.zeros(n*n);q[mask]=1/mask.sum()
    lam_min=8/h**2*np.sin(np.pi/(2*(n+1)))**2
    return L,B,q,lam_min


def _features(p):
    p=np.atleast_2d(p);return np.column_stack((np.ones(len(p)),p,p*p,p[:,0]*p[:,2],p[:,1]*p[:,3],p[:,4]*p[:,5]))

def _truth_coeff(p):
    p=np.atleast_2d(p);d,mu,k,a,b,c=p.T
    return np.column_stack((.6+.08*np.sin(a),.20+.05*b,.15+.04*a*b,.11+.025*np.sin(2*b),.08+.02*mu,.06+.02*k,.05+.015*c,.04+.012*a*c,.035+.01*b*c,.03+.008*d))

def _sample(n,seed,shift=False):
    rng=np.random.default_rng(seed)
    if shift:
        d=rng.uniform(.55,.85,n);mu=rng.uniform(.8,1.4,n);k=rng.uniform(1.0,1.8,n);a=rng.uniform(.5,1.2,n);b=rng.uniform(.4,1.1,n);c=rng.uniform(.4,1.0,n)
    else:
        d=rng.uniform(.8,1.2,n);mu=rng.uniform(.3,.9,n);k=rng.uniform(.3,1.0,n);a=rng.uniform(-.6,.7,n);b=rng.uniform(-.5,.7,n);c=rng.uniform(-.4,.6,n)
    return np.column_stack((d,mu,k,a,b,c))

def _forcing(L,B,p):
    coeff=_truth_coeff(p);u=B@coeff.T;out=[]
    for j,pp in enumerate(np.atleast_2d(p)):
        d,mu,k=pp[:3];z=u[:,j];out.append(d*(L@z)+mu*z+k*z**3)
    return np.column_stack(out),u,coeff

def _fit_surrogate(p,c,ridge=2e-3):
    X=_features(p);reg=np.eye(X.shape[1]);reg[0,0]=0;return np.linalg.solve(X.T@X+ridge*reg,X.T@c)

def _predict(B,coef,p):return B@(_features(p)@coef).T

def _residual(L,u,f,d,mu,k):return d*(L@u)+mu*u+k*u**3-f

def _linear_solve(J,r,tol=1e-9,maxiter=80):
    diag=J.diagonal();M=LinearOperator(J.shape,matvec=lambda x:x/np.maximum(diag,1e-12));cnt=[0]
    def cb(_):cnt[0]+=1
    x,info=cg(J,-r,rtol=tol,atol=0,maxiter=maxiter,M=M,callback=cb)
    if info!=0:
        x=spsolve(J,-r);return x,cnt[0],True
    return x,cnt[0],False

def _step(L,u,f,d,mu,k):
    r=_residual(L,u,f,d,mu,k);J=d*L+sparse.diags(mu+3*k*u*u,format="csr");du,lin,fallback=_linear_solve(J,r);return u+du,lin,fallback

def _solve(L,u0,f,d,mu,k,tol=1e-10,maxiter=12):
    u=u0.copy();nit=0;lit=0;fallbacks=0
    for it in range(maxiter):
        r=_residual(L,u,f,d,mu,k)
        if np.linalg.norm(r)/np.sqrt(len(u))<=tol:break
        u,li,fb=_step(L,u,f,d,mu,k);nit=it+1;lit+=li;fallbacks+=int(fb)
    return u,nit,lit,fallbacks

def _cert(L,u,f,d,mu,k,q,lam_min):
    r=_residual(L,u,f,d,mu,k);lower=d*lam_min+mu;eb=np.linalg.norm(r)/lower;qb=np.linalg.norm(q)*eb
    return float(eb),float(qb),float(np.linalg.norm(r)/np.sqrt(len(u)))


def run_experiment(output_dir,seeds=None):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);seeds=tuple(seeds or SEED_POOLS["final_confirmation"]);start=perf_counter();L,B,q,lam_min=_grid(128);QOI_TOL=2e-5
    # Pooled offline surrogate training.
    train=np.vstack([_sample(25,50_000_000+s,False) for s in SEED_POOLS["base_training"]]);_,_,c=_forcing(L,B,train);t0=perf_counter();coef=_fit_surrogate(train,c);offline=perf_counter()-t0
    rows=[];gaps=[];checks={"qoi_bound_violations":0,"uncertified_stops":0,"linear_fallbacks":0}
    for seed in seeds:
        for cond,shift in (("id",False),("shift",True)):
            pars=_sample(6,51_000_000+seed*10+(1 if shift else 0),shift);f,truth,_=_forcing(L,B,pars);guess=_predict(B,coef,pars)
            for j,p in enumerate(pars):
                d,mu,k=p[:3];fj=f[:,j];ut=truth[:,j];u0=np.zeros_like(ut);ug=guess[:,j];methods={}
                t=perf_counter();cold,nit,lit,fb=_solve(L,u0,fj,d,mu,k);methods["cold_newton"]=(cold,perf_counter()-t,nit,lit,True);checks["linear_fallbacks"]+=fb
                t=perf_counter();warm,nit,lit,fb=_solve(L,ug,fj,d,mu,k);methods["warm_newton"]=(warm,perf_counter()-t,nit,lit,True);checks["linear_fallbacks"]+=fb
                t=perf_counter();one,li,fb=_step(L,ug,fj,d,mu,k);eb,qb,res=_cert(L,one,fj,d,mu,k,q,lam_min);methods["one_newton"]=(one,perf_counter()-t,1,li,qb<=QOI_TOL);checks["linear_fallbacks"]+=int(fb)
                t=perf_counter();u=ug.copy();nit=0;lit=0;cert=False
                for it in range(10):
                    eb,qb,res=_cert(L,u,fj,d,mu,k,q,lam_min)
                    if qb<=QOI_TOL:cert=True;break
                    u,li,fb=_step(L,u,fj,d,mu,k);nit+=1;lit+=li;checks["linear_fallbacks"]+=int(fb)
                if not cert:
                    eb,qb,res=_cert(L,u,fj,d,mu,k,q,lam_min);cert=qb<=QOI_TOL+1e-12
                methods["anytime_qoi"]=(u,perf_counter()-t,nit,lit,cert)
                t=perf_counter();methods["surrogate_only"]=(ug,perf_counter()-t,0,0,False)
                qerrs=[]
                for name,(z,secs,iters,lins,cert) in methods.items():
                    ferr=float(np.linalg.norm(z-ut)/np.sqrt(len(z)));qerr=float(abs(q@(z-ut)));eb,qb,res=_cert(L,z,fj,d,mu,k,q,lam_min)
                    if cert and qerr>qb+1e-10:checks["qoi_bound_violations"]+=1
                    if name=="anytime_qoi" and not cert:checks["uncertified_stops"]+=1
                    rows.append({"data_seed":seed,"condition":cond,"case":j,"method":name,"field_rmse":ferr,"qoi_abs_error":qerr,"qoi_bound":qb,"residual_rmse":res,"seconds":secs,"newton_iterations":iters,"linear_iterations":lins,"certified":int(cert),"qoi_tolerance":QOI_TOL})
                    qerrs.append(qerr)
                gaps.append({"data_seed":seed,"condition":cond,"case":j,**decision_gap([abs(q@(cold-ut))],[abs(q@(methods["anytime_qoi"][0]-ut))],[min(qerrs)],methods["cold_newton"][1],methods["anytime_qoi"][1])})
    if checks["qoi_bound_violations"] or checks["uncertified_stops"]:raise AssertionError(checks)
    csv_write(out/"sparse_pde_cases.csv",rows);csv_write(out/"pde_gap_audit.csv",gaps)
    agg=aggregate(rows,["condition","method"],["field_rmse","qoi_abs_error","qoi_bound","seconds","newton_iterations","linear_iterations","certified"])
    # Amortization: offline fit plus online query cost against cold Newton.
    amort=[]
    for cond in ("id","shift"):
        vals={r["method"]:r for r in agg if r["condition"]==cond}
        tc=vals["cold_newton"]["seconds_mean"];ta=vals["anytime_qoi"]["seconds_mean"]
        be=float(offline/max(tc-ta,1e-12)) if tc>ta else float("inf")
        amort.append({"condition":cond,"offline_seconds":offline,"cold_seconds":tc,"anytime_seconds":ta,"break_even_queries":be})
    dump_json(out/"amortization.json",amort)
    result={"module":"pde_v8","config":{"grid":128,"dof":16384,"qoi_tolerance":QOI_TOL,"final_cases":len(seeds)*12},"aggregate":agg,"amortization":amort,"checks":checks,"gaps":gaps,"offline_training_seconds":offline,"elapsed_seconds":perf_counter()-start,"limitations":["Manufactured 2-D monotone reaction-diffusion problems with known low-rank solution family.","The warm-start model is ridge regression on modal coefficients, not a general neural operator.","The certificate is discrete and applies to the declared finite-dimensional operator and QoI."]}
    dump_json(out/"summary.json",result);return result
