"""v8 PHT: hard clock baseline, direct expert selection, ID shield and selective risk."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import json, math
import numpy as np

from pht_abc_pinn_v2.pht import (
    Observations, HiddenTruth, generate_data, fit_parametric_clock,
    fit_neural_clock, estimate_training_prior, nominal_clock,
    constrained_ls, exposure, physical_predict,
)
from pht_abc_pinn_v3.pht import posterior_with_evidence, fit_regressor, sensor_features
from pht_abc_pinn_v4.pht import GuardedClock, _head_sensor, _head_health, _head_full
from pht_abc_pinn_v5.pht import _diagnostics, _prediction_metrics
from pht_abc_pinn_v7.pht import CompactResidualClock, fit_compact_clock
from pht_abc_pinn_v7.common import PairwiseMarginModel, GroupErrorModel, observable_group
from pht_abc_pinn_v8.common import (
    SEED_POOLS, CONDITIONS, csv_write, dump_json, aggregate,
    decision_gap, sha256,
)

EXPERT_NAMES=("physical","sensor","health","mixed")
CLOCK_NAMES=("parametric","neural","guarded","compact")
_SYSTEM=None


def _concat_obs(items):
    return Observations(
        np.concatenate([x.times for x in items]),
        np.concatenate([x.loads for x in items]),
        np.concatenate([x.sensor for x in items]),
        np.concatenate([x.future_load for x in items]),
        float(items[0].noise_sd),
    )

def _concat_truth(items):
    return HiddenTruth(
        np.concatenate([x.d0 for x in items]),
        np.concatenate([x.rate for x in items]),
        np.concatenate([x.tau for x in items]),
        np.concatenate([x.rul for x in items]),
    )

def _pool(seeds,n,offset,condition="id"):
    pairs=[generate_data(n,30_000_000+int(s)*10000+offset,"nonlinear_clock",condition) for s in seeds]
    return _concat_obs([p[0] for p in pairs]),_concat_truth([p[1] for p in pairs])


def _physical_hard(obs,param,neural,guarded,prior,order=64):
    vals=[];probs=[]
    for clock in (param,neural,guarded):
        p=posterior_with_evidence(obs,clock,prior,order=order)
        vals.append(p["rul"]);probs.append(p["failure_probability"])
    pred=np.column_stack(vals);prob=np.stack(probs,axis=1)
    # observable support type from loads only
    past=(np.max(obs.loads,axis=1)>.7)|(np.min(obs.loads,axis=1)<-.7)
    future=(~past)&((obs.future_load>.7)|(obs.future_load<-.7))
    idx=np.where(past,1,np.where(future,2,1))
    return pred[np.arange(len(obs)),idx],prob[np.arange(len(obs)),idx],pred,idx


def _clock_diagnostics(obs,param,neural,hard_pred,all_pred):
    low,high=-.6,.6
    past=np.maximum(0,np.maximum(low-np.min(obs.loads,axis=1),np.max(obs.loads,axis=1)-high))
    future=np.maximum(0,np.maximum(low-obs.future_load,obs.future_load-high))
    sensor_res=np.sqrt(np.mean((obs.sensor-np.mean(obs.sensor,axis=1,keepdims=True))**2,axis=1))
    disagreement=np.std(all_pred,axis=1)
    return np.column_stack((past,future,sensor_res,disagreement,hard_pred,np.mean(all_pred,axis=1)))

@dataclass
class PHTSystem:
    param:object
    neural:object
    guarded:object
    compact:object
    prior:object
    encoders:tuple
    heads:dict
    pair_models:dict
    eta:float
    eta_id:float
    error_ranker:GroupErrorModel
    train_info:dict

    def health(self,obs):
        vals=[np.exp(np.clip(e.predict(sensor_features(obs))[:,0],-10,10)) for e in self.encoders]
        return vals[0],vals[1],np.sqrt(vals[0]*vals[1])

    def expert_predictions(self,obs):
        physical,_,clock_preds,_=_physical_hard(obs,self.param,self.neural,self.guarded,self.prior)
        h1,h2,h=self.health(obs)
        sensor=np.maximum(0,self.heads["sensor"].predict(_head_sensor(obs))[:,0])
        health=np.maximum(0,self.heads["health"].predict(_head_health(obs,h))[:,0])
        mixed=np.maximum(0,self.heads["mixed"].predict(_head_full(obs,h))[:,0])
        pred=np.column_stack((physical,sensor,health,mixed))
        diag=_diagnostics(obs,h1,h2,self.param,-.6,.6)
        feat=np.column_stack((diag,pred,np.std(pred,axis=1),np.abs(sensor-health),np.abs(mixed-physical),np.std(clock_preds,axis=1)))
        groups=observable_group(feat)
        return pred,feat,groups

    def select(self,obs):
        pred,feat,groups=self.expert_predictions(obs)
        n=len(pred);idx=np.zeros(n,dtype=int);current=pred[:,0].copy()
        for cand in (1,2,3):
            for inc in range(cand):
                ids=np.flatnonzero(idx==inc)
                if not len(ids):continue
                model=self.pair_models[(inc,cand)]
                lower=model.lower(feat[ids],pred[ids,inc],pred[ids,cand],groups[ids])
                improve=2*np.abs(pred[ids,cand]-pred[ids,inc])*lower
                threshold=np.where(groups[ids]=="id",self.eta_id,self.eta)
                take=improve>threshold
                chosen=ids[take];idx[chosen]=cand;current[chosen]=pred[chosen,cand]
        return current,idx,pred,feat,groups

    def error_upper(self,obs):
        selected,_,_,feat,groups=self.select(obs)
        x=np.column_stack((feat,selected))
        return self.error_ranker.upper(x,groups)


def _collect_rep(system_parts,seeds,n,offset):
    X=[];P=[];Y=[];G=[];C=[]
    for si,s in enumerate(seeds):
        for ci,c in enumerate(CONDITIONS):
            obs,truth=generate_data(n,31_000_000+int(s)*10000+offset+ci,"nonlinear_clock",c)
            pred,feat,groups=system_parts(obs)
            X.append(feat);P.append(pred);Y.append(truth.rul);G.append(groups);C.append(np.array([c]*len(obs),object))
    return np.vstack(X),np.vstack(P),np.concatenate(Y),np.concatenate(G),np.concatenate(C)


def build_system(force=False):
    global _SYSTEM
    if _SYSTEM is not None and not force:return _SYSTEM
    # Clock training pools.
    train,truth=_pool(SEED_POOLS["base_training"],200,1,"id")
    val,vtruth=_pool(SEED_POOLS["base_training"],60,2,"id")
    param,pinfo=fit_parametric_clock(train)
    neural,ninfo=fit_neural_clock(train,val,seed=17,steps=500)
    prior=estimate_training_prior(train,nominal_clock)
    guarded=GuardedClock(param,neural,float(train.loads.min()),float(train.loads.max()))
    compact,cinfo=fit_compact_clock(train,pinfo,n_basis=6)
    # Separate representation encoder and head data.
    A,At=_pool(SEED_POOLS["base_training"],180,10,"id");Av,Avt=_pool(SEED_POOLS["base_training"],60,11,"id")
    B,Bt=_pool(SEED_POOLS["base_training"],180,12,"id");Bv,Bvt=_pool(SEED_POOLS["base_training"],60,13,"id")
    enc=[];enc_info=[]
    for init in (17,29):
        e,info=fit_regressor(sensor_features(A),np.log(At.tau[:,-1]),sensor_features(Av),np.log(Avt.tau[:,-1]),init,steps=500)
        enc.append(e);enc_info.append(info)
    def hp(obs):
        h=[np.exp(np.clip(e.predict(sensor_features(obs))[:,0],-10,10)) for e in enc]
        return h[0],h[1],np.sqrt(h[0]*h[1])
    hb=hp(B)[2];hvb=hp(Bv)[2];heads={};head_info={}
    for name,(x,xv) in {"sensor":(_head_sensor(B),_head_sensor(Bv)),"health":(_head_health(B,hb),_head_health(Bv,hvb)),"mixed":(_head_full(B,hb),_head_full(Bv,hvb))}.items():
        model,info=fit_regressor(x,Bt.rul,xv,Bvt.rul,23,steps=500);heads[name]=model;head_info[name]=info
    # Temporary expert function for selector pools.
    def expert_fn(obs):
        physical,_,clock_preds,_=_physical_hard(obs,param,neural,guarded,prior)
        h1,h2,h=hp(obs)
        sensor=np.maximum(0,heads["sensor"].predict(_head_sensor(obs))[:,0]);health=np.maximum(0,heads["health"].predict(_head_health(obs,h))[:,0]);mixed=np.maximum(0,heads["mixed"].predict(_head_full(obs,h))[:,0])
        pred=np.column_stack((physical,sensor,health,mixed));diag=_diagnostics(obs,h1,h2,param,-.6,.6)
        feat=np.column_stack((diag,pred,np.std(pred,axis=1),np.abs(sensor-health),np.abs(mixed-physical),np.std(clock_preds,axis=1)))
        return pred,feat,observable_group(feat)
    fit_seeds=SEED_POOLS["selector_development"][:3];tune_seeds=SEED_POOLS["selector_development"][3:]
    xfit,pfit,yfit,gfit,_=_collect_rep(expert_fn,fit_seeds,70,100)
    xtune,ptune,ytune,gtune,ctune=_collect_rep(expert_fn,tune_seeds,80,200)
    xcal,pcal,ycal,gcal,_=_collect_rep(expert_fn,SEED_POOLS["calibration"][:3],70,300)
    pair={}
    for i in range(4):
        for j in range(i+1,4):
            pair[(i,j)]=PairwiseMarginModel.fit(xfit,pfit[:,i],pfit[:,j],yfit,gfit,xcal,pcal[:,i],pcal[:,j],ycal,gcal,alpha=.1,ridge=.2)
    def tournament(pred,feat,groups,eta,eta_id):
        idx=np.zeros(len(pred),int);out=pred[:,0].copy()
        for cand in (1,2,3):
            for inc in range(cand):
                ids=np.flatnonzero(idx==inc)
                if not len(ids):continue
                lo=pair[(inc,cand)].lower(feat[ids],pred[ids,inc],pred[ids,cand],groups[ids]);gain=2*np.abs(pred[ids,cand]-pred[ids,inc])*lo
                th=np.where(groups[ids]=="id",eta_id,eta);take=gain>th;chosen=ids[take];idx[chosen]=cand;out[chosen]=pred[chosen,cand]
        return out,idx
    best=None
    id_best=min(np.sqrt(np.mean((ptune[ctune=="id",0]-ytune[ctune=="id"])**2)),np.sqrt(np.mean((ptune[ctune=="id",3]-ytune[ctune=="id"])**2)))
    for eta in (0.,.01,.03,.05,.1,.2):
        for eta_id in (.02,.05,.1,.2,.4):
            sel,idx=tournament(ptune,xtune,gtune,eta,eta_id)
            mean=[]
            for c in CONDITIONS:
                ids=ctune==c;mean.append(np.sqrt(np.mean((sel[ids]-ytune[ids])**2)))
            idrm=mean[0];valid=idrm<=1.01*id_best
            key=(0 if valid else 1,float(np.mean(mean)),idrm,float(np.mean(idx!=0)))
            if best is None or key<best[0]:best=(key,eta,eta_id,mean)
    eta,eta_id=best[1],best[2]
    # Error ranker uses tune data, calibrated on held-out calibration seeds.
    tune_sel,_=tournament(ptune,xtune,gtune,eta,eta_id)
    xec,pec,yec,gec,_=_collect_rep(expert_fn,SEED_POOLS["calibration"][3:],100,400)
    cal_sel,_=tournament(pec,xec,gec,eta,eta_id)
    ranker=GroupErrorModel.fit(np.column_stack((xtune,tune_sel)),np.abs(tune_sel-ytune),gtune,np.column_stack((xec,cal_sel)),np.abs(cal_sel-yec),gec,alpha=.2,ridge=.15)
    info={"parametric":pinfo,"neural":ninfo,"compact":cinfo,"encoder":enc_info,"heads":head_info,"eta":eta,"eta_id":eta_id,"tuning_condition_rmse":dict(zip(CONDITIONS,best[3]))}
    _SYSTEM=PHTSystem(param,neural,guarded,compact,prior,tuple(enc),heads,pair,eta,eta_id,ranker,info)
    return _SYSTEM


def _clock_metrics(system,seeds):
    rows=[];gaps=[]
    for seed in seeds:
        for ci,c in enumerate(CONDITIONS):
            obs,truth=generate_data(120,32_000_000+seed*10000+ci,"nonlinear_clock",c)
            vals=[]
            for clock in (system.param,system.neural,system.guarded,system.compact):
                vals.append(posterior_with_evidence(obs,clock,system.prior,order=64)["rul"])
            pred=np.column_stack(vals);past=(np.max(obs.loads,axis=1)>.7);future=(~past)&(obs.future_load>.7);hard=np.where(past,pred[:,1],np.where(future,pred[:,2],pred[:,1]));compact_rule=np.where(past,pred[:,1],np.where(future,pred[:,3],pred[:,3]));oracle=pred[np.arange(len(pred)),np.argmin(np.abs(pred-truth.rul[:,None]),axis=1)]
            methods={"hard_router":hard,"compact_rule":compact_rule,"oracle_all":oracle,"parametric":pred[:,0],"neural":pred[:,1],"guarded":pred[:,2],"compact":pred[:,3]}
            for nm,p in methods.items():rows.append({"data_seed":seed,"condition":c,"method":nm,**_prediction_metrics(truth.rul,p),"n_test":len(obs)})
            gaps.append({"data_seed":seed,"condition":c,**decision_gap((hard-truth.rul)**2,(compact_rule-truth.rul)**2,(oracle-truth.rul)**2)})
    return rows,gaps


def run_experiment(output_dir,seeds=None):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);system=build_system();seeds=tuple(seeds or SEED_POOLS["final_confirmation"]);start=perf_counter()
    clock_rows,clock_gaps=_clock_metrics(system,seeds)
    rows=[];choices=[];gaps=[];selective=[];decision=[]
    for seed in seeds:
        for ci,c in enumerate(CONDITIONS):
            obs,truth=generate_data(120,33_000_000+seed*10000+ci,"nonlinear_clock",c)
            t=perf_counter();sel,idx,pred,feat,groups=system.select(obs);secs=perf_counter()-t;oracle_idx=np.argmin(np.abs(pred-truth.rul[:,None]),axis=1);oracle=pred[np.arange(len(pred)),oracle_idx]
            methods={"v8_selector":sel,"oracle_all":oracle,"physical":pred[:,0],"sensor":pred[:,1],"health":pred[:,2],"mixed":pred[:,3]}
            for nm,p in methods.items():rows.append({"data_seed":seed,"condition":c,"method":nm,**_prediction_metrics(truth.rul,p),"n_test":len(obs),"inference_seconds":secs if nm=="v8_selector" else 0.})
            gaps.append({"data_seed":seed,"condition":c,**decision_gap((pred[:,0]-truth.rul)**2,(sel-truth.rul)**2,(oracle-truth.rul)**2,0.,secs)})
            choices.append({"data_seed":seed,"condition":c,"selection_rates":{EXPERT_NAMES[j]:float(np.mean(idx==j)) for j in range(4)},"oracle_rates":{EXPERT_NAMES[j]:float(np.mean(oracle_idx==j)) for j in range(4)}})
            eu=system.error_ranker.upper(np.column_stack((feat,sel)),groups);order=np.argsort(eu)
            for cov in (1.,.9,.8):
                keep=order[:max(1,int(np.ceil(cov*len(order))))];selective.append({"data_seed":seed,"condition":c,"coverage":cov,"rmse":float(np.sqrt(np.mean((sel[keep]-truth.rul[keep])**2))),"mae":float(np.mean(np.abs(sel[keep]-truth.rul[keep]))),"n_kept":len(keep),"mean_error_upper":float(np.mean(eu[keep]))})
            for i in range(len(obs)):
                decision.append({"module":"pht","data_seed":seed,"condition":c,"case":i,"selected":EXPERT_NAMES[int(idx[i])],"oracle":EXPERT_NAMES[int(oracle_idx[i])],"prediction":float(sel[i]),"truth":float(truth.rul[i]),"error_upper":float(eu[i]),"group":str(groups[i])})
    csv_write(out/"clock_metrics.csv",clock_rows);csv_write(out/"representation_metrics.csv",rows);csv_write(out/"representation_choices.csv",choices);csv_write(out/"representation_selective.csv",selective);csv_write(out/"clock_gap_audit.csv",clock_gaps);csv_write(out/"representation_gap_audit.csv",gaps);csv_write(out/"decision_log.csv",decision)
    modeldir=out/"models";modeldir.mkdir(exist_ok=True);system.neural.net.save(modeldir/"neural_clock.npz")
    for i,e in enumerate(system.encoders):e.save(modeldir/f"encoder_{i}.npz")
    for n,h in system.heads.items():h.save(modeldir/f"head_{n}.npz")
    dump_json(out/"training.json",system.train_info)
    result={"module":"pht_v8","seed_pools":{k:list(v) for k,v in SEED_POOLS.items()},"clock":{"aggregate":aggregate(clock_rows,["condition","method"],["rmse","mae"]),"gaps":clock_gaps},"representation":{"aggregate":aggregate(rows,["condition","method"],["rmse","mae"]),"selective":aggregate(selective,["condition","coverage"],["rmse","mae","mean_error_upper"]),"choices":choices,"gaps":gaps},"elapsed_seconds":perf_counter()-start,"limitations":["Synthetic cumulative-exposure proxy, not the original three-stage PHT LSTM or C-MAPSS.","Selector groups are declared observable synthetic regimes; unknown shift is not guaranteed.","Pairwise selection is calibrated on finite synthetic groups and final performance is confirmatory only for the declared generator."]}
    dump_json(out/"summary.json",result);return result
