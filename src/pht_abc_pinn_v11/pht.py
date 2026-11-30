"""v11 experiment 2: explicit noise specialist gated against the frozen tri-regime physics model."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from types import SimpleNamespace
from pht_abc_pinn_v2.pht import Observations,generate_data,fit_parametric_clock,fit_neural_clock,estimate_training_prior,nominal_clock,physical_predict
from pht_abc_pinn_v4.pht import GuardedClock
from pht_abc_pinn_v7.pht import fit_compact_clock
from pht_abc_pinn_v10.pht import Pack,_pack,_train_xgb,_train_seq,_tri_predictions
from .common import CONDITIONS,SEED_POOLS,csv_write,dump_json,aggregate,rmse,mae,seed_all


def _concat_obs(items):
    return Observations(np.concatenate([x.times for x in items]),np.concatenate([x.loads for x in items]),np.concatenate([x.sensor for x in items]),np.concatenate([x.future_load for x in items]),float(items[0].noise_sd))
_CLOCK_SYSTEM=None
def build_clock_system():
    global _CLOCK_SYSTEM
    if _CLOCK_SYSTEM is not None:return _CLOCK_SYSTEM
    tr=[];va=[]
    for s in SEED_POOLS["training"]:
        tr.append(generate_data(60,139_000_000+s,"nonlinear_clock","id")[0]);va.append(generate_data(25,139_500_000+s,"nonlinear_clock","id")[0])
    train=_concat_obs(tr);val=_concat_obs(va);param,pinfo=fit_parametric_clock(train);neural,ninfo=fit_neural_clock(train,val,seed=17,steps=120);prior=estimate_training_prior(train,nominal_clock);guarded=GuardedClock(param,neural,float(train.loads.min()),float(train.loads.max()));compact,cinfo=fit_compact_clock(train,pinfo,n_basis=6)
    _CLOCK_SYSTEM=SimpleNamespace(param=param,neural=neural,guarded=guarded,compact=compact,prior=prior,train_info={"param":pinfo,"neural":ninfo,"compact":cinfo});return _CLOCK_SYSTEM


def _fast_tri_predictions(system,p):
    obs=Observations(p.times,p.loads,p.sensor,p.future,0.01)
    pred=np.column_stack([physical_predict(obs,c)["rul"] for c in (system.param,system.neural,system.guarded,system.compact)])
    past=(np.max(p.loads,1)>.7)|(np.min(p.loads,1)<-.7);future=(~past)&((p.future>.7)|(p.future<-.7));tri=pred[np.arange(p.n),np.where(past,1,np.where(future,2,3))];hard=pred[np.arange(p.n),np.where(past,1,np.where(future,2,1))]
    return hard,tri,pred

def _concat(ps):
    return Pack(*(np.concatenate([getattr(p,k) for p in ps]) for k in ("times","loads","sensor","future","rul","tau")))
def _pool(seeds,n,conds,offset):
    return _concat([_pack((s,),n,c,offset+ci*1000) for s in seeds for ci,c in enumerate(conds)])
def _diag(system,p,tri,special):
    s=p.sensor;t=p.times
    ds=np.diff(s,axis=1);dds=np.diff(ds,axis=1)
    tc=t-t.mean(1,keepdims=True);coef=np.sum(tc*(s-s.mean(1,keepdims=True)),axis=1)/np.maximum(np.sum(tc**2,axis=1),1e-9)
    fit=s.mean(1,keepdims=True)+coef[:,None]*tc
    residual=np.sqrt(np.mean((s-fit)**2,axis=1))
    _,_,clock=_fast_tri_predictions(system,p)
    past=((p.loads.max(1)>.7)|(p.loads.min(1)<-.7)).astype(float)
    future=((past==0)&((p.future>.7)|(p.future<-.7))).astype(float)
    return np.column_stack((s.std(1),ds.std(1),dds.std(1),residual,np.ptp(s,axis=1),np.mean(np.abs(ds),axis=1),np.abs(tri-special),np.std(clock,axis=1),past,future,p.times[:,-1]))
@dataclass
class Gate:
    model:object;threshold:float;specialist_name:str;noise_threshold:float
    def predict(self,X,tri,special,p):
        prob=self.model.predict_proba(X)[:,1]
        support=(X[:,-3]>0)|(X[:,-2]>0)
        use=(prob>=self.threshold)&(~support)
        return np.where(use,special,tri),use,prob
def run_experiment(output_dir,seeds=None):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);t0=perf_counter();seed_all(17);system=build_clock_system();seeds=tuple(seeds or SEED_POOLS["confirmation"])
    train=_pool(SEED_POOLS["training"],100,("id","noisy"),1)
    dev=_pool(SEED_POOLS["development"][:3],90,("id","noisy"),2)
    tune=_pool(SEED_POOLS["development"][3:],120,("id","noisy"),3)
    xgb,xdev=_train_xgb(train,dev,True)
    gru,gdev=_train_seq("gru",train,dev,True,48,.1,seed=37,max_epochs=30)
    specialists={"xgboost":xgb,"gru":gru};dev_scores={"xgboost":xdev,"gru":gdev}
    # Select the noise specialist using noisy development performance only.
    dev_noisy=_pool(SEED_POOLS["development"][:3],90,("noisy",),9)
    specialist_name=min(specialists,key=lambda n:rmse(dev_noisy.rul,specialists[n].predict(dev_noisy)));specialist=specialists[specialist_name]
    tri_dev,_,_=_fast_tri_predictions(system,dev);sp_dev=specialist.predict(dev);X=_diag(system,dev,tri_dev,sp_dev);y=(np.abs(sp_dev-dev.rul)<np.abs(tri_dev-dev.rul)).astype(int)
    clf=HistGradientBoostingClassifier(max_depth=3,learning_rate=.05,max_iter=180,l2_regularization=2.,random_state=41).fit(X,y)
    tri_t,_,_=_fast_tri_predictions(system,tune);sp_t=specialist.predict(tune);Xt=_diag(system,tune,tri_t,sp_t);pt=clf.predict_proba(Xt)[:,1]
    # Tune a conservative gate and a transparent noise threshold.
    best=None
    for th in (.35,.45,.55,.65,.75,.85):
        use=(pt>=th)&(Xt[:,-3]==0)&(Xt[:,-2]==0);pred=np.where(use,sp_t,tri_t)
        ids=np.arange(len(pred));half=len(ids)//2
        # pooled objective plus 1% ID non-inferiority shield, tune pack order alternates conditions.
        idmask=np.tile(np.r_[np.ones(120,bool),np.zeros(120,bool)],len(SEED_POOLS["development"][3:]))
        idr=rmse(tune.rul[idmask],pred[idmask]);idbase=rmse(tune.rul[idmask],tri_t[idmask]);noisemask=~idmask
        key=(0 if idr<=1.01*idbase else 1,rmse(tune.rul,pred),rmse(tune.rul[noisemask],pred[noisemask]),-use.mean())
        if best is None or key<best[0]:best=(key,th)
    threshold=best[1]
    # Simple threshold baseline on linear residual.
    noise_idx=3
    candidates=np.quantile(Xt[:,noise_idx],np.linspace(.2,.9,15));nb=None
    for q in candidates:
        use=(Xt[:,noise_idx]>=q)&(Xt[:,-3]==0)&(Xt[:,-2]==0);pred=np.where(use,sp_t,tri_t)
        key=(rmse(tune.rul,pred),q)
        if nb is None or key<nb:nb=key
    noise_threshold=float(nb[1]);gate=Gate(clf,threshold,specialist_name,noise_threshold)
    rows=[];decisions=[]
    for seed in seeds:
        for ci,c in enumerate(CONDITIONS):
            p=_pack((seed,),160,c,20+ci);tri,_,_= _fast_tri_predictions(system,p);sp=specialist.predict(p);xx=_diag(system,p,tri,sp);gp,use,prob=gate.predict(xx,tri,sp,p)
            simple_use=(xx[:,noise_idx]>=noise_threshold)&(xx[:,-3]==0)&(xx[:,-2]==0);simple=np.where(simple_use,sp,tri)
            oracle=np.where(np.abs(sp-p.rul)<np.abs(tri-p.rul),sp,tri)
            for name,pred in {"tri_regime":tri,f"specialist_{specialist_name}":sp,"noise_threshold_gate":simple,"gbdt_noise_gate":gp,"oracle_two_expert":oracle}.items():
                rows.append({"data_seed":seed,"condition":c,"method":name,"rmse":rmse(p.rul,pred),"mae":mae(p.rul,pred),"specialist_rate":float(np.mean((pred==sp)&(sp!=tri)))})
            for i in range(p.n):decisions.append({"data_seed":seed,"condition":c,"case":i,"gate_probability":float(prob[i]),"selected_specialist":int(use[i]),"simple_selected":int(simple_use[i]),"tri_error":float(abs(tri[i]-p.rul[i])),"specialist_error":float(abs(sp[i]-p.rul[i]))})
    csv_write(out/"metrics.csv",rows);csv_write(out/"decisions.csv",decisions)
    result={"experiment":2,"name":"pht_noise_specialist_gate","aggregate":aggregate(rows,["condition","method"],["rmse","mae","specialist_rate"]),"selection":{"specialist":specialist_name,"development_rmse":dev_scores,"gate_threshold":threshold,"noise_threshold":noise_threshold,"positive_rate":float(y.mean())},"elapsed_seconds":perf_counter()-t0,"limitations":["Synthetic declared noise mechanism.","Gate is trained only on ID/noisy development cases and is hard-shielded on load OOD."]}
    dump_json(out/"summary.json",result);return result
