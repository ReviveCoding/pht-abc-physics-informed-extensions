"""v12 PHT: multi-axis quality diagnosis and conservative specialist routing."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
from pht_abc_pinn_v10.pht import Pack,_pack,_train_xgb,_train_seq
from pht_abc_pinn_v11.pht import build_clock_system,_fast_tri_predictions
from .common import V12_SEEDS,csv_write,dump_json,aggregate,rmse,mae,seed_all

MODES=("id","noisy","missing","short","missing_noisy","short_noisy","heldout_load","heldout_noisy","future_load_shift")

@dataclass
class QPack:
    pack:Pack
    missing_rate:np.ndarray
    prefix_fraction:np.ndarray
    mode:str
    @property
    def n(self):return self.pack.n

def _copy_pack(p, sensor=None, times=None, loads=None, rul=None, tau=None):
    return Pack(p.times.copy() if times is None else times,p.loads.copy() if loads is None else loads,p.sensor.copy() if sensor is None else sensor,p.future.copy(),p.rul.copy() if rul is None else rul,p.tau.copy() if tau is None else tau)

def _quality_pack(seed,n,mode,offset=0):
    base_mode=mode if mode in ("id","noisy","heldout_load","heldout_noisy","future_load_shift") else "id"
    p=_pack((seed,),n,base_mode,offset)
    rng=np.random.default_rng(330_000_000+seed*100+offset+sum(map(ord,mode)))
    miss=np.zeros(n,float);prefix=np.ones(n,float)
    sensor=p.sensor.copy();times=p.times.copy();loads=p.loads.copy();rul=p.rul.copy();tau=p.tau.copy()
    if "missing" in mode:
        for i in range(n):
            rate=float(rng.uniform(.18,.42));m=max(1,int(round(rate*sensor.shape[1])));idx=np.sort(rng.choice(sensor.shape[1],m,replace=False));miss[i]=m/sensor.shape[1]
            keep=np.array([j for j in range(sensor.shape[1]) if j not in set(idx)])
            if len(keep)<2:keep=np.array([0,sensor.shape[1]-1])
            sensor[i,idx]=np.interp(idx,keep,sensor[i,keep])
    if "short" in mode:
        for i in range(n):
            k=int(rng.integers(4,7));prefix[i]=k/sensor.shape[1]
            delta=max(0.0,float(tau[i,-1]-tau[i,k-1]));rul[i]+=delta
            old_t=times[i,:k].copy();new_t=np.linspace(old_t[0],old_t[-1],sensor.shape[1]);
            sensor[i]=np.interp(new_t,old_t,sensor[i,:k]);times[i]=new_t;tau[i]=np.interp(new_t,old_t,tau[i,:k]);
            old_l_t=old_t[:-1] if len(old_t)>1 else old_t;old_l=loads[i,:max(1,k-1)].copy();
            loads[i]=np.interp(new_t[:-1],old_l_t,old_l)
    if mode.endswith("_noisy") and mode not in ("heldout_noisy",):
        scale=float(np.std(sensor)*.22+.015);sensor+=rng.normal(0,scale,sensor.shape)
    return QPack(_copy_pack(p,sensor,times,loads,rul,tau),miss,prefix,mode)

def _concat(qs,mode="pooled"):
    p=Pack(*(np.concatenate([getattr(q.pack,k) for q in qs]) for k in ("times","loads","sensor","future","rul","tau")))
    return QPack(p,np.concatenate([q.missing_rate for q in qs]),np.concatenate([q.prefix_fraction for q in qs]),mode)

def _pool(seeds,n,modes,offset):
    return _concat([_quality_pack(s,n,m,offset+mi*1000) for s in seeds for mi,m in enumerate(modes)])

def _diag(system,q,tri,preds):
    p=q.pack;s=p.sensor;t=p.times;ds=np.diff(s,axis=1);dds=np.diff(ds,axis=1)
    tc=t-t.mean(1,keepdims=True);den=np.maximum(np.sum(tc**2,axis=1),1e-9);coef=np.sum(tc*(s-s.mean(1,keepdims=True)),axis=1)/den;fit=s.mean(1,keepdims=True)+coef[:,None]*tc
    resid=np.sqrt(np.mean((s-fit)**2,axis=1));const=np.mean(np.abs(ds)<1e-8,axis=1);past=((p.loads.max(1)>.7)|(p.loads.min(1)<-.7)).astype(float);future=((past==0)&((p.future>.7)|(p.future<-.7))).astype(float)
    dis=np.column_stack([np.abs(preds[:,i]-tri) for i in range(preds.shape[1])]);spread=np.std(np.column_stack((tri,preds)),axis=1)
    return np.column_stack((s.std(1),ds.std(1),dds.std(1),resid,np.ptp(s,axis=1),np.mean(np.abs(ds),axis=1),const,q.missing_rate,q.prefix_fraction,past,future,p.times[:,-1],spread,dis,preds,tri))

def _expert_predictions(system,q,experts):
    _,tri,_=_fast_tri_predictions(system,q.pack)
    ps=np.column_stack([experts[n].predict(q.pack) for n in experts])
    return tri,ps

@dataclass
class MultiAxisGate:
    clf:object
    err_models:list
    prob_threshold:float
    margin:float
    expert_names:tuple
    def predict(self,X,tri,ps):
        support=(X[:,9]>0)|(X[:,10]>0)
        prob=self.clf.predict_proba(X);pred_err=np.column_stack([m.predict(X) for m in self.err_models])
        all_pred=np.column_stack((tri,ps));choice=np.argmin(pred_err,axis=1);bestprob=prob[np.arange(len(X)),choice]
        incumbent=pred_err[:,0];gain=incumbent-pred_err[np.arange(len(X)),choice]
        use=(choice>0)&(bestprob>=self.prob_threshold)&(gain>=self.margin)&(~support)
        final_choice=np.where(use,choice,0);pred=all_pred[np.arange(len(X)),final_choice]
        return pred,final_choice,bestprob,gain,pred_err

def _hard_multi_axis_choices(X,q,noise_threshold,winner):
    """Observable quality hierarchy with a hard load-OOD shield."""
    ch=np.zeros(len(X),dtype=int);support=(X[:,9]>0)|(X[:,10]>0);high_noise=X[:,2]>noise_threshold
    for i in range(len(X)):
        if support[i]: ch[i]=0
        elif q.missing_rate[i]>.01: ch[i]=winner["missing_noisy"] if high_noise[i] else winner["missing"]
        elif q.prefix_fraction[i]<.99: ch[i]=winner["short_noisy"] if high_noise[i] else winner["short"]
        elif high_noise[i]: ch[i]=winner["noisy"]
        else: ch[i]=winner["id"]
    return ch

def run_experiment(output_dir,seeds=None):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);t0=perf_counter();seed_all(83);system=build_clock_system();seeds=tuple(seeds or V12_SEEDS['confirmation'])
    train=_pool(V12_SEEDS['training'],80,("id","noisy","missing","short","missing_noisy","short_noisy"),1)
    dev=_pool(V12_SEEDS['development'][:3],70,("id","noisy","missing","short","missing_noisy","short_noisy"),2)
    tune=_pool(V12_SEEDS['development'][3:],90,("id","noisy","missing","short","missing_noisy","short_noisy"),3)
    xgb,_=_train_xgb(train.pack,dev.pack,True);gru,_=_train_seq("gru",train.pack,dev.pack,True,48,.1,seed=87,max_epochs=32)
    experts={"xgboost":xgb,"gru":gru};names=tuple(experts)
    tri,ps=_expert_predictions(system,dev,experts);X=_diag(system,dev,tri,ps);allp=np.column_stack((tri,ps));loss=np.abs(allp-dev.pack.rul[:,None]);label=np.argmin(loss,axis=1)
    clf=HistGradientBoostingClassifier(max_depth=4,learning_rate=.05,max_iter=220,l2_regularization=3.,random_state=89).fit(X,label)
    err_models=[HistGradientBoostingRegressor(max_depth=3,learning_rate=.05,max_iter=180,l2_regularization=3.,random_state=100+j).fit(X,np.log1p(loss[:,j])) for j in range(allp.shape[1])]
    tri_t,ps_t=_expert_predictions(system,tune,experts);Xt=_diag(system,tune,tri_t,ps_t);true=tune.pack.rul
    best=None
    for th in (.35,.45,.55,.65,.75,.85):
      for mar in (0.,.03,.06,.1,.15):
        gate=MultiAxisGate(clf,err_models,th,mar,names);pred,ch,_,_,_=gate.predict(Xt,tri_t,ps_t)
        idmask=np.zeros(len(true),bool);block=90;nm=6
        for b in range(len(V12_SEEDS['development'][3:])):idmask[(b*nm)*block:(b*nm+1)*block]=True
        key=(0 if rmse(true[idmask],pred[idmask])<=1.01*rmse(true[idmask],tri_t[idmask]) else 1,rmse(true,pred),np.max([rmse(true[i*block:(i+1)*block],pred[i*block:(i+1)*block]) for i in range(nm*len(V12_SEEDS['development'][3:]))]),-np.mean(ch>0))
        if best is None or key<best[0]:best=(key,gate)
    gate=best[1]
    tune_modes={}
    for mi,mode in enumerate(("id","noisy","missing","short","missing_noisy","short_noisy")):
        q=_concat([_quality_pack(ss,90,mode,3+mi*1000) for ss in V12_SEEDS['development'][3:]],mode);tr,pp=_expert_predictions(system,q,experts);xx=_diag(system,q,tr,pp);aa=np.column_stack((tr,pp));rms=[rmse(q.pack.rul,aa[:,j]) for j in range(aa.shape[1])];tune_modes[mode]=(q,tr,pp,xx)
        if mi==0: hard_winner={}
        hard_winner[mode]=int(np.argmin(rms))
    hard_noise_threshold=float(np.quantile(tune_modes['id'][3][:,2],.99))
    rows=[];decisions=[]
    for seed in seeds:
      for mi,mode in enumerate(MODES):
        q=_quality_pack(seed,180,mode,20+mi);tri,ps=_expert_predictions(system,q,experts);Xq=_diag(system,q,tri,ps);gp,ch,prob,gain,_=gate.predict(Xq,tri,ps);allp=np.column_stack((tri,ps));oracle=allp[np.arange(q.n),np.argmin(np.abs(allp-q.pack.rul[:,None]),axis=1)]
        hard_ch=_hard_multi_axis_choices(Xq,q,hard_noise_threshold,hard_winner);hard_pred=allp[np.arange(q.n),hard_ch]
        methods={"tri_regime":tri,"xgboost":ps[:,0],"gru":ps[:,1],"multi_axis_gate":gp,"hard_multi_axis_rule":hard_pred,"oracle_three_expert":oracle}
        for nm,pred in methods.items():
            sr=float(np.mean(ch>0)) if nm=="multi_axis_gate" else (float(np.mean(hard_ch>0)) if nm=="hard_multi_axis_rule" else 0.)
            rows.append({"data_seed":seed,"condition":mode,"method":nm,"rmse":rmse(q.pack.rul,pred),"mae":mae(q.pack.rul,pred),"switch_rate":sr})
        for i in range(q.n):decisions.append({"data_seed":seed,"condition":mode,"case":i,"choice":int(ch[i]),"hard_choice":int(hard_ch[i]),"probability":float(prob[i]),"predicted_gain":float(gain[i]),"missing_rate":float(q.missing_rate[i]),"prefix_fraction":float(q.prefix_fraction[i]),"tri_error":float(abs(tri[i]-q.pack.rul[i])),"xgb_error":float(abs(ps[i,0]-q.pack.rul[i])),"gru_error":float(abs(ps[i,1]-q.pack.rul[i]))})
    csv_write(out/'metrics.csv',rows);csv_write(out/'decisions.csv',decisions)
    agg=aggregate(rows,["condition","method"],["rmse","mae","switch_rate"])
    result={"module":"pht_multi_axis_gate","aggregate":agg,"selection":{"prob_threshold":gate.prob_threshold,"margin":gate.margin,"experts":["tri_regime",*names],"development_positive_rates":{str(i):float(np.mean(label==i)) for i in range(3)},"hard_rule":{"noise_threshold":hard_noise_threshold,"winner":{k:["tri_regime",*names][v] for k,v in hard_winner.items()},"load_ood_shield":True}},"elapsed_seconds":perf_counter()-t0,"limitations":["Synthetic multi-failure-mode corruption study.","Missingness is imputed and short-prefix sequences are padded; C-MAPSS is evaluated separately.","The hard rule uses observable synthetic corruption axes and is not yet a real-data gate."]}
    dump_json(out/'summary.json',result);return result
