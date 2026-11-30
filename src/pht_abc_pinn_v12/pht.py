"""v12 priority experiment 1: multi-axis PHT quality diagnosis and specialist routing."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
from pht_abc_pinn_v10.pht import Pack,_pack,_train_xgb,_train_seq
from pht_abc_pinn_v11.pht import build_clock_system,_fast_tri_predictions
from .common import SEED_POOLS,seed_all,rmse,mae,quantile_higher,csv_write,dump_json,aggregate,paired_ci

CONDITIONS=('id','noisy','missing','short_history','missing_noisy','heldout_load','heldout_noisy','future_load_shift')
EXPERTS=('tri','noise_xgb','missing_xgb','short_gru')

def _concat(ps):
    return Pack(*(np.concatenate([getattr(p,k) for p in ps]) for k in ('times','loads','sensor','future','rul','tau')))

def _missing(p,seed,frac=(.2,.45)):
    rng=np.random.default_rng(seed);s=p.sensor.copy();n,T=s.shape;mask=np.zeros_like(s,bool)
    for i in range(n):
        k=max(1,int(round(rng.uniform(*frac)*T)));ids=rng.choice(np.arange(T-1),size=min(k,T-1),replace=False);mask[i,ids]=True
        obs=np.flatnonzero(~mask[i]);s[i]=np.interp(np.arange(T),obs,s[i,obs])
    q=Pack(p.times.copy(),p.loads.copy(),s,p.future.copy(),p.rul.copy(),p.tau.copy())
    return q,mask.mean(1),np.ones(n)

def _short(p,seed,k_range=(3,5)):
    rng=np.random.default_rng(seed);n,T=p.sensor.shape;ss=np.empty_like(p.sensor);ll=np.empty_like(p.loads);tt=np.empty_like(p.times);frac=np.empty(n)
    for i in range(n):
        k=int(rng.integers(k_range[0],k_range[1]+1));start=T-k;x=np.linspace(p.times[i,start],p.times[i,-1],T)
        tt[i]=x;ss[i]=np.interp(x,p.times[i,start:],p.sensor[i,start:]);xload=np.linspace(p.times[i,start],p.times[i,-1],p.loads.shape[1]);ll[i]=np.interp(xload,p.times[i,1:],p.loads[i]);frac[i]=(p.times[i,-1]-p.times[i,start])/max(p.times[i,-1]-p.times[i,0],1e-8)
    q=Pack(tt,ll,ss,p.future.copy(),p.rul.copy(),p.tau.copy())
    return q,np.zeros(n),frac

def _make(condition,seeds,n,offset):
    if condition in ('id','noisy','heldout_load','heldout_noisy','future_load_shift'):
        p=_pack(tuple(seeds),n,condition,offset);return p,np.zeros(p.n),np.ones(p.n)
    if condition=='missing':return _missing(_pack(tuple(seeds),n,'id',offset),offset+17)
    if condition=='short_history':return _short(_pack(tuple(seeds),n,'id',offset),offset+23)
    if condition=='missing_noisy':return _missing(_pack(tuple(seeds),n,'noisy',offset),offset+29)
    raise ValueError(condition)

def _diag(system,p,meta,preds):
    missing_frac,prefix_frac=meta;s=p.sensor;t=p.times;ds=np.diff(s,axis=1);dds=np.diff(ds,axis=1)
    tc=t-t.mean(1,keepdims=True);coef=np.sum(tc*(s-s.mean(1,keepdims=True)),axis=1)/np.maximum(np.sum(tc**2,axis=1),1e-9);fit=s.mean(1,keepdims=True)+coef[:,None]*tc
    residual=np.sqrt(np.mean((s-fit)**2,axis=1));past=((p.loads.max(1)>.7)|(p.loads.min(1)<-.7)).astype(float);future=((past==0)&((p.future>.7)|(p.future<-.7))).astype(float)
    disagreement=np.std(preds,axis=1);bestgap=np.partition(np.abs(preds-preds[:,0,None]),1,axis=1)[:,1]
    return np.column_stack((s.std(1),ds.std(1),dds.std(1),residual,np.ptp(s,axis=1),np.mean(np.abs(ds),axis=1),missing_frac,prefix_frac,past,future,disagreement,bestgap,p.times[:,-1]))

def _preds(system,models,p):
    _,tri,_=_fast_tri_predictions(system,p)
    return np.column_stack((tri,models['noise_xgb'].predict(p),models['missing_xgb'].predict(p),models['short_gru'].predict(p)))

def _train_models():
    train_id,_,_=_make('id',SEED_POOLS['training'],70,10);dev_id,_,_=_make('id',SEED_POOLS['development'],45,11)
    tr_no,_,_=_make('noisy',SEED_POOLS['training'],70,20);dv_no,_,_=_make('noisy',SEED_POOLS['development'],45,21)
    tr_m,_,_=_make('missing',SEED_POOLS['training'],70,30);dv_m,_,_=_make('missing',SEED_POOLS['development'],45,31)
    tr_mn,_,_=_make('missing_noisy',SEED_POOLS['training'],50,32);dv_mn,_,_=_make('missing_noisy',SEED_POOLS['development'],35,33)
    tr_s,_,_=_make('short_history',SEED_POOLS['training'],70,40);dv_s,_,_=_make('short_history',SEED_POOLS['development'],45,41)
    noise,_=_train_xgb(_concat((train_id,tr_no)),_concat((dev_id,dv_no)),True)
    missing,_=_train_xgb(_concat((train_id,tr_m,tr_mn)),_concat((dev_id,dv_m,dv_mn)),True)
    short,_=_train_seq('gru',_concat((train_id,tr_s)),_concat((dev_id,dv_s)),True,48,.1,seed=81,max_epochs=28)
    return {'noise_xgb':noise,'missing_xgb':missing,'short_gru':short}

@dataclass
class RegretGate:
    models:list;q:list;margin:float
    def predict(self,X,preds,shield):
        upper=np.column_stack([m.predict(X)+qq for m,qq in zip(self.models,self.q)])
        choice=1+np.argmin(upper,axis=1);best=np.min(upper,axis=1);choice=np.where((best<-self.margin)&(~shield),choice,0)
        return preds[np.arange(len(preds)),choice],choice,upper

def run_experiment(output_dir,seeds=None):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);t0=perf_counter();seed_all(79);system=build_clock_system();models=_train_models();seeds=tuple(seeds or SEED_POOLS['confirmation'])
    train_conditions=('id','noisy','missing','short_history','missing_noisy')
    devpacks=[];calpacks=[]
    for i,c in enumerate(train_conditions):
        devpacks.append((c,*_make(c,SEED_POOLS['development'],65,100+i)))
        calpacks.append((c,*_make(c,SEED_POOLS['calibration'],70,200+i)))
    Xs=[];ys=[];reg=[[],[],[]]
    for c,p,mf,pf in devpacks:
        pr=_preds(system,models,p);X=_diag(system,p,(mf,pf),pr);loss=(pr-p.rul[:,None])**2;Xs.append(X);ys.append(np.argmin(loss,axis=1))
        for j in range(3):reg[j].append(loss[:,j+1]-loss[:,0])
    X=np.vstack(Xs);y=np.concatenate(ys)
    flat=HistGradientBoostingClassifier(max_depth=4,learning_rate=.05,max_iter=180,l2_regularization=2.,random_state=87).fit(X,y)
    rmodels=[]
    for j in range(3):rmodels.append(HistGradientBoostingRegressor(loss='absolute_error',max_depth=3,learning_rate=.05,max_iter=180,l2_regularization=3.,random_state=90+j).fit(X,np.concatenate(reg[j])))
    # Tune one-sided regret calibration on a disjoint calibration pool.
    cal_records=[];qs=[[] for _ in range(3)];noise_res=[]
    for c,p,mf,pf in calpacks:
        pr=_preds(system,models,p);xx=_diag(system,p,(mf,pf),pr);loss=(pr-p.rul[:,None])**2
        residuals=[]
        for j,m in enumerate(rmodels):
            rr=loss[:,j+1]-loss[:,0]-m.predict(xx);qs[j].extend(rr.tolist());residuals.append(rr)
        cal_records.append((c,p,pr,xx,loss))
        if c=='id':noise_res.extend(xx[:,3].tolist())
    best=None
    for qlevel in (.5,.6,.7,.8,.9):
      qtry=[quantile_higher(z,qlevel) for z in qs]
      gtry=RegretGate(rmodels,qtry,0.)
      rms=[];unsafe=[];id_ok=True
      for c,p,pr,xx,loss in cal_records:
        pred,ch,_=gtry.predict(xx,pr,np.zeros(p.n,bool));rms.append(rmse(p.rul,pred));unsafe.append(float(np.mean((ch>0)&((pred-p.rul)**2>(pr[:,0]-p.rul)**2))))
        if c=='id' and rms[-1]>1.02*rmse(p.rul,pr[:,0]):id_ok=False
      key=(0 if id_ok and np.mean(unsafe)<=.12 else 1,float(np.mean(rms)),float(np.max(rms)),float(np.mean(unsafe)),-qlevel)
      if best is None or key<best[0]:best=(key,qtry,qlevel)
    q=best[1];qlevel=best[2];gate=RegretGate(rmodels,q,0.)
    noise_threshold=float(np.quantile(noise_res,.95))
    rows=[];dec=[]
    for seed in seeds:
      for ci,c in enumerate(CONDITIONS):
        p,mf,pf=_make(c,(seed,),160,300+ci);pr=_preds(system,models,p);xx=_diag(system,p,(mf,pf),pr);shield=(xx[:,8]>0)|(xx[:,9]>0)
        gp,ch,upper=gate.predict(xx,pr,shield)
        fch=flat.predict(xx);fch=np.where(shield,0,fch);flatp=pr[np.arange(p.n),fch]
        # transparent hierarchical rule with OOD shield
        rch=np.zeros(p.n,int);rch=np.where((mf>=.15)&(~shield),2,rch);rch=np.where((pf<.7)&(~shield)&(rch==0),3,rch);rch=np.where((xx[:,3]>=noise_threshold)&(~shield)&(rch==0),1,rch);rulep=pr[np.arange(p.n),rch]
        och=np.argmin((pr-p.rul[:,None])**2,axis=1);oracle=pr[np.arange(p.n),och]
        methods={'tri_regime':pr[:,0],'noise_xgb':pr[:,1],'missing_xgb':pr[:,2],'short_gru':pr[:,3],'flat_gate':flatp,'hierarchical_rule':rulep,'calibrated_regret_gate':gp,'oracle':oracle}
        for name,pred in methods.items():
            choice={'flat_gate':fch,'hierarchical_rule':rch,'calibrated_regret_gate':ch,'oracle':och}.get(name,np.full(p.n,EXPERTS.index(name) if name in EXPERTS else 0))
            unsafe=float(np.mean((choice>0)&((pred-p.rul)**2>(pr[:,0]-p.rul)**2)))
            rows.append({'data_seed':seed,'condition':c,'method':name,'rmse':rmse(p.rul,pred),'mae':mae(p.rul,pred),'switch_rate':float(np.mean(choice>0)),'unsafe_switch_rate':unsafe})
        for i in range(p.n):dec.append({'seed':seed,'condition':c,'case':i,'missing_frac':float(mf[i]),'prefix_frac':float(pf[i]),'flat_choice':int(fch[i]),'rule_choice':int(rch[i]),'regret_choice':int(ch[i]),'oracle_choice':int(och[i]),'tri_error':float(abs(pr[i,0]-p.rul[i]))})
    agg=aggregate(rows,['condition','method'],['rmse','mae','switch_rate','unsafe_switch_rate'])
    macro=[]
    for m in sorted({r['method'] for r in rows}):
        per=[]
        for seed in seeds:per.append(np.mean([r['rmse'] for r in rows if r['method']==m and r['data_seed']==seed]))
        macro.append({'method':m,'macro_rmse':float(np.mean(per)),'macro_sd':float(np.std(per,ddof=1)),'ci95':paired_ci(per)})
    csv_write(out/'metrics.csv',rows);csv_write(out/'decisions.csv',dec)
    result={'experiment':'pht_multi_axis_gate','aggregate':agg,'macro':macro,'calibration_q':q,'calibration_level':qlevel,'noise_threshold':noise_threshold,'experts':list(EXPERTS),'elapsed_seconds':perf_counter()-t0,'limitations':['Synthetic multi-axis corruption benchmark.','Short-history condition uses a shorter observation window resampled to the same sequence length.','C-MAPSS multi-seed training is a separate data-gated experiment.']};dump_json(out/'summary.json',result);return result
