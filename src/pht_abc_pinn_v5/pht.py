"""PHT v5: observable uncertainty routers for clocks and RUL representations.

Synthetic mechanism study.  Frozen v2 clocks and the v3 posterior are reused.
The new components are trained only on independent development units and are
compared with the strong parametric, neural and v4 support-gated baselines.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from pht_abc_pinn.nn import MLP
from pht_abc_pinn_v2.pht import (
    NeuralClock, generate_data, nominal_clock, fit_parametric_clock,
    estimate_training_prior, physical_predict, exposure, constrained_ls, HORIZONS,
)
from pht_abc_pinn_v3.pht import (
    posterior_with_evidence, fit_regressor, sensor_features, _aggregate,
)
from pht_abc_pinn_v4.pht import GuardedClock, _head_sensor, _head_health, _head_full

CONDITIONS=("id","noisy","heldout_load","heldout_noisy","future_load_shift")
EXPERT_NAMES=("parametric","neural","guarded")
HEAD_NAMES=("sensor","health","mixed")


def _csv(path,rows):
    if not rows:return
    with Path(path).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def _outside_distance(x,low,high):
    x=np.asarray(x,float)
    return np.maximum(low-x,0)+np.maximum(x-high,0)


def _clock_fit_residual(obs,clock):
    tau=exposure(obs,clock)
    d,k=constrained_ls(tau,obs.sensor)
    residual=obs.sensor-(d[:,None]+k[:,None]*tau)
    return np.mean(residual**2,axis=1)


def _clock_features(obs,low,high,parametric,neural,pred_p,pred_n):
    past=_outside_distance(obs.loads,low,high).max(axis=1)
    future=_outside_distance(obs.future_load,low,high)
    rp=_clock_fit_residual(obs,parametric)
    rn=_clock_fit_residual(obs,neural)
    noise=np.sqrt(np.minimum(rp,rn)+1e-12)
    ratio=np.log((rn+1e-10)/(rp+1e-10))
    disagreement=np.abs(pred_n-pred_p)/(1+0.5*(np.abs(pred_n)+np.abs(pred_p)))
    return np.column_stack((past,future,noise,ratio,disagreement))


class SoftmaxRouter:
    def __init__(self, n_features, n_experts, l2=.02, worst_weight=.25):
        self.n_features=n_features;self.n_experts=n_experts;self.l2=l2;self.worst_weight=worst_weight
        self.mean=None;self.scale=None;self.coef=None

    def _design(self,x):
        z=(np.asarray(x,float)-self.mean)/self.scale
        return np.column_stack((np.ones(len(z)),z))

    def fit(self,x,pred,y,groups=None):
        x=np.asarray(x,float);pred=np.asarray(pred,float);y=np.asarray(y,float)
        self.mean=x.mean(axis=0);self.scale=np.maximum(x.std(axis=0),1e-8)
        z=self._design(x);e=self.n_experts;d=z.shape[1]
        if groups is None:groups=np.zeros(len(y),int)
        groups=np.asarray(groups)
        unique=np.unique(groups)
        yscale=max(float(np.std(y)),1e-6)
        def objective(flat):
            w=flat.reshape(d,e);weights=softmax(z@w,axis=1);out=np.sum(weights*pred,axis=1)
            err=(out-y)/yscale
            base=np.mean(err**2)
            group_losses=np.array([np.mean(err[groups==g]**2) for g in unique])
            # Smooth worst-regime penalty.
            tau=.2;mx=tau*np.log(np.exp(group_losses/tau).sum())
            return base+self.worst_weight*mx+self.l2*np.mean(w[1:]**2)
        res=minimize(objective,np.zeros(d*e),method="L-BFGS-B",options={"maxiter":400,"ftol":1e-11})
        self.coef=res.x.reshape(d,e)
        return {"success":bool(res.success),"message":str(res.message),"objective":float(res.fun),"iterations":int(res.nit)}

    def weights(self,x):
        return softmax(self._design(x)@self.coef,axis=1)

    def predict(self,x,pred):
        w=self.weights(x);return np.sum(w*np.asarray(pred,float),axis=1),w


def _prediction_metrics(truth,pred,prob=None):
    r={"rmse":float(np.sqrt(np.mean((pred-truth)**2))),"mae":float(np.mean(np.abs(pred-truth)))}
    if prob is not None:
        event=truth[:,None]<=np.asarray(HORIZONS)
        r["brier"]=float(np.mean((prob-event)**2))
    return r


def _posterior_experts(obs,clocks,prior):
    means=[];probs=[]
    for c in clocks:
        p=posterior_with_evidence(obs,c,prior,order=128)
        means.append(p["rul"]);probs.append(p["failure_probability"])
    return np.column_stack(means),np.stack(probs,axis=1)


def _fit_clock_router(seed,train,parametric,neural,guarded,prior,low,high):
    features=[];preds=[];probs=[];truths=[];groups=[]
    for gi,condition in enumerate(CONDITIONS):
        obs,truth=generate_data(100,80_000_000+int(seed)*1000+gi,"nonlinear_clock",condition)
        p,pr=_posterior_experts(obs,(parametric,neural,guarded),prior)
        f=_clock_features(obs,low,high,parametric,neural,p[:,0],p[:,1])
        features.append(f);preds.append(p);probs.append(pr);truths.append(truth.rul);groups.append(np.full(len(obs),gi))
    x=np.vstack(features);p=np.vstack(preds);y=np.concatenate(truths);g=np.concatenate(groups)
    router=SoftmaxRouter(x.shape[1],3,l2=.03,worst_weight=.35)
    info=router.fit(x,p,y,g)
    return router,info


def _clock_experiment(out,seeds):
    rows=[];selections=[];weight_rows=[]
    root=Path(__file__).resolve().parents[1]
    for seed in seeds:
        train,_=generate_data(320,int(seed)*1000+101,"nonlinear_clock","id")
        parametric,param_info=fit_parametric_clock(train)
        prior=estimate_training_prior(train,nominal_clock)
        ck=root/"results/v2/pht/models"/f"clock_{seed}_nonlinear_clock_11.npz"
        neural=NeuralClock(11);neural.net=MLP.load(ck)
        low,high=float(train.loads.min()),float(train.loads.max())
        guarded=GuardedClock(parametric,neural,low,high)
        router,info=_fit_clock_router(seed,train,parametric,neural,guarded,prior,low,high)
        selections.append({"data_seed":int(seed),"router":info,"checkpoint":str(ck.relative_to(root)),"sha256":hashlib.sha256(ck.read_bytes()).hexdigest(),"parametric":param_info})
        for ci,condition in enumerate(CONDITIONS):
            obs,truth=generate_data(160,81_000_000+int(seed)*1000+ci,"nonlinear_clock",condition)
            pred,prob=_posterior_experts(obs,(parametric,neural,guarded),prior)
            feat=_clock_features(obs,low,high,parametric,neural,pred[:,0],pred[:,1])
            routed,w=router.predict(feat,pred);rprob=np.einsum("ne,neh->nh",w,prob)
            past=feat[:,0]>0;future=feat[:,1]>0
            hard=np.where(past,pred[:,1],np.where(future,pred[:,2],pred[:,1]))
            hard_prob=np.where(past[:,None],prob[:,1,:],np.where(future[:,None],prob[:,2,:],prob[:,1,:]))
            for j,name in enumerate(EXPERT_NAMES):
                rows.append({"data_seed":int(seed),"condition":condition,"method":name+"_posterior",**_prediction_metrics(truth.rul,pred[:,j],prob[:,j,:]),"n_test":len(obs)})
            rows.append({"data_seed":int(seed),"condition":condition,"method":"hard_ood_type_router",**_prediction_metrics(truth.rul,hard,hard_prob),"n_test":len(obs)})
            rows.append({"data_seed":int(seed),"condition":condition,"method":"uncertainty_soft_router",**_prediction_metrics(truth.rul,routed,rprob),"n_test":len(obs)})
            for j,name in enumerate(EXPERT_NAMES):
                weight_rows.append({"data_seed":int(seed),"condition":condition,"expert":name,"mean_weight":float(w[:,j].mean()),"sd_weight":float(w[:,j].std())})
    _csv(out/"clock_router_metrics.csv",rows);_csv(out/"clock_router_weights.csv",weight_rows)
    (out/"clock_router_training.json").write_text(json.dumps(selections,indent=2,allow_nan=False))
    return {"aggregate":_aggregate(rows,["condition","method"],["rmse","mae","brier"]),"weights":weight_rows,"training":selections,"raw":rows}


def _parametric_exposure_end(obs,parametric):
    return exposure(obs,parametric)[:,-1]


def _diagnostics(obs,health1,health2,parametric,low,high):
    past=_outside_distance(obs.loads,low,high).max(axis=1)
    future=_outside_distance(obs.future_load,low,high)
    logh1=np.log(np.maximum(health1,1e-10));logh2=np.log(np.maximum(health2,1e-10))
    uncertainty=np.abs(logh1-logh2)
    taup=_parametric_exposure_end(obs,parametric)
    clock_diff=np.abs(.5*(logh1+logh2)-np.log(np.maximum(taup,1e-10)))
    rp=_clock_fit_residual(obs,parametric)
    sensor_resid=np.sqrt(rp+1e-12)
    return np.column_stack((past,future,uncertainty,clock_diff,sensor_resid))


def _representation_experiment(out,seeds):
    rows=[];risk_rows=[];weight_rows=[];training=[]
    for seed in seeds:
        base=82_000_000+int(seed)*1000
        A,At=generate_data(320,base+1,"nonlinear_clock","id");Av,Avt=generate_data(120,base+2,"nonlinear_clock","id")
        B,Bt=generate_data(320,base+3,"nonlinear_clock","id");Bv,Bvt=generate_data(120,base+4,"nonlinear_clock","id")
        parametric,_=fit_parametric_clock(A);low,high=float(A.loads.min()),float(A.loads.max())
        encoders=[]
        for init in (11,29):
            enc,info=fit_regressor(sensor_features(A),np.log(At.tau[:,-1]),sensor_features(Av),np.log(Avt.tau[:,-1]),init)
            encoders.append(enc);training.append({"data_seed":int(seed),"component":f"encoder_{init}",**info})
        def health_pair(obs):
            h=[np.exp(np.clip(e.predict(sensor_features(obs))[:,0],-10,10)) for e in encoders]
            return h[0],h[1],np.sqrt(h[0]*h[1])
        hb1,hb2,hb=health_pair(B);hv1,hv2,hv=health_pair(Bv)
        heads={}
        specs={"sensor":(_head_sensor(B),_head_sensor(Bv)),"health":(_head_health(B,hb),_head_health(Bv,hv)),"mixed":(_head_full(B,hb),_head_full(Bv,hv))}
        for name,(x,xv) in specs.items():
            head,info=fit_regressor(x,Bt.rul,xv,Bvt.rul,11);heads[name]=head;training.append({"data_seed":int(seed),"component":f"head_{name}",**info})
        # Independent multi-regime development data for the router.
        dx=[];dp=[];dy=[];dg=[]
        for gi,condition in enumerate(CONDITIONS):
            obs,truth=generate_data(120,base+30+gi,"nonlinear_clock",condition)
            h1,h2,h=health_pair(obs)
            pred=np.column_stack((np.maximum(0,heads["sensor"].predict(_head_sensor(obs))[:,0]),np.maximum(0,heads["health"].predict(_head_health(obs,h))[:,0]),np.maximum(0,heads["mixed"].predict(_head_full(obs,h))[:,0])))
            dx.append(_diagnostics(obs,h1,h2,parametric,low,high));dp.append(pred);dy.append(truth.rul);dg.append(np.full(len(obs),gi))
        router=SoftmaxRouter(5,3,l2=.04,worst_weight=.5);rinfo=router.fit(np.vstack(dx),np.vstack(dp),np.concatenate(dy),np.concatenate(dg));training.append({"data_seed":int(seed),"component":"representation_router",**rinfo})
        for ci,condition in enumerate(CONDITIONS):
            obs,truth=generate_data(160,base+60+ci,"nonlinear_clock",condition)
            h1,h2,h=health_pair(obs);diag=_diagnostics(obs,h1,h2,parametric,low,high)
            pred=np.column_stack((np.maximum(0,heads["sensor"].predict(_head_sensor(obs))[:,0]),np.maximum(0,heads["health"].predict(_head_health(obs,h))[:,0]),np.maximum(0,heads["mixed"].predict(_head_full(obs,h))[:,0])))
            routed,w=router.predict(diag,pred)
            past=diag[:,0]>0;future=diag[:,1]>0
            support=pred[:,2].copy();support[future]=pred[future,0];support[past]=pred[past,1]
            for j,name in enumerate(("sensor_only","health_only","sensor_health")):
                rows.append({"data_seed":int(seed),"condition":condition,"method":name,**_prediction_metrics(truth.rul,pred[:,j]),"n_test":len(obs)})
            rows.append({"data_seed":int(seed),"condition":condition,"method":"support_gate",**_prediction_metrics(truth.rul,support),"n_test":len(obs)})
            rows.append({"data_seed":int(seed),"condition":condition,"method":"uncertainty_router",**_prediction_metrics(truth.rul,routed),"n_test":len(obs)})
            for j,name in enumerate(HEAD_NAMES):
                weight_rows.append({"data_seed":int(seed),"condition":condition,"expert":name,"mean_weight":float(w[:,j].mean()),"sd_weight":float(w[:,j].std())})
            uncertainty=np.sum(w*(pred-routed[:,None])**2,axis=1)+diag[:,2]**2
            order=np.argsort(uncertainty)
            for coverage in (1.,.9,.8):
                keep=order[:max(1,int(np.ceil(len(order)*coverage)))]
                risk_rows.append({"data_seed":int(seed),"condition":condition,"coverage":coverage,"rmse":float(np.sqrt(np.mean((routed[keep]-truth.rul[keep])**2))),"mae":float(np.mean(np.abs(routed[keep]-truth.rul[keep]))),"n_kept":len(keep)})
    _csv(out/"representation_router_metrics.csv",rows);_csv(out/"representation_router_weights.csv",weight_rows);_csv(out/"selective_risk.csv",risk_rows);(out/"representation_training.json").write_text(json.dumps(training,indent=2,allow_nan=False))
    return {"aggregate":_aggregate(rows,["condition","method"],["rmse","mae"]),"selective":_aggregate(risk_rows,["condition","coverage"],["rmse","mae"]),"weights":weight_rows,"training":training,"raw":rows}


def run_experiment(output_dir,seeds):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);started=perf_counter()
    clock=_clock_experiment(out,seeds);representation=_representation_experiment(out,seeds)
    result={"module":"pht_v5","config":{"seeds":list(map(int,seeds)),"conditions":list(CONDITIONS),"clock_experts":list(EXPERT_NAMES),"head_experts":list(HEAD_NAMES)},"clock_router":clock,"representation_router":representation,"elapsed_seconds":perf_counter()-started,"limitations":["Synthetic cumulative-exposure proxy, not the published PHT LSTM benchmark.","Routers use independent labeled development units and must be refit for a new target population.","Selective risk is descriptive unless an independent risk-control procedure is added."]}
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False));return result
