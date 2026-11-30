"""v9 PHT: tri-regime clock, physical-posterior residual correction, group error ranking."""
from __future__ import annotations
from pathlib import Path
from time import perf_counter
from dataclasses import dataclass
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor

from pht_abc_pinn_v2.pht import generate_data
from pht_abc_pinn_v3.pht import posterior_with_evidence
from pht_abc_pinn_v8.pht import build_system
from pht_abc_pinn_v7.common import observable_group
from pht_abc_pinn_v9.common import SEED_POOLS,CONDITIONS,csv_write,dump_json,aggregate,decision_gap,rmse,mae,upper_order

EXPERTS=("physical","sensor","health","mixed")


def _collect(system,seeds,n,offset):
    rows=[]
    for si,s in enumerate(seeds):
        for ci,c in enumerate(CONDITIONS):
            obs,truth=generate_data(n,90_000_000+int(s)*10000+offset+ci,"nonlinear_clock",c)
            pred,feat,groups=system.expert_predictions(obs)
            width=np.maximum(.25,np.std(pred,axis=1)+np.abs(pred[:,3]-pred[:,0])*.25)
            z=np.column_stack((feat,pred[:,1:]-pred[:,[0]],width))
            rows.append((c,obs,truth.rul,pred,z,groups,width))
    return rows


def _tri_clock(system,obs):
    vals=[]
    for clock in (system.param,system.neural,system.guarded,system.compact):
        vals.append(posterior_with_evidence(obs,clock,system.prior,order=64)["rul"])
    pred=np.column_stack(vals)
    past=(np.max(obs.loads,axis=1)>.7)|(np.min(obs.loads,axis=1)<-.7)
    future=(~past)&((obs.future_load>.7)|(obs.future_load<-.7))
    noisy=np.std(obs.sensor-np.mean(obs.sensor,axis=1,keepdims=True),axis=1)>.021
    # compact for ID/noise, neural for past OOD, guarded for future-only OOD
    idx=np.where(past,1,np.where(future,2,3))
    return pred[np.arange(len(pred)),idx],pred,idx,noisy

@dataclass
class ResidualCorrector:
    kind:str
    model:object
    group_models:dict
    kappa:float
    lambdas:dict
    id_enabled:bool
    def _base_pred(self,x,groups):
        if self.kind=="ridge":return self.model.predict(x)
        if self.kind=="gbr":return self.model.predict(x)
        out=self.model.predict(x)
        for g,m in self.group_models.items():
            ids=np.asarray(groups)==g
            if ids.any():out[ids]=m.predict(x[ids])
        return out
    def predict(self,x,groups,width):
        raw=self._base_pred(x,groups)
        lam=np.array([self.lambdas.get(str(g),self.lambdas.get("global",1.)) for g in groups])
        if not self.id_enabled:lam=np.where(np.asarray(groups)=="id",0.,lam)
        corr=lam*raw
        return np.clip(corr,-self.kappa*width,self.kappa*width)

@dataclass
class ErrorRanker:
    model:object
    q:dict
    def score(self,x):return np.maximum(0,np.expm1(self.model.predict(x)))
    def upper(self,x,groups):
        s=self.score(x);return np.array([max(0,v+self.q.get(str(g),self.q["global"])) for v,g in zip(s,groups)])


def _stack(parts):
    return (np.vstack([p[4] for p in parts]),np.concatenate([p[2] for p in parts]),np.vstack([p[3] for p in parts]),np.concatenate([p[5] for p in parts]),np.concatenate([p[6] for p in parts]),np.concatenate([[p[0]]*len(p[2]) for p in parts]))


def _fit_correctors(train,dev):
    X,y,pred,g,w,c=_stack(train);Xd,yd,pd,gd,wd,cd=_stack(dev);target=y-pred[:,0]
    candidates=[]
    for alpha in (.1,1.,10.):
        m=Ridge(alpha=alpha).fit(X,target);candidates.append((f"ridge_{alpha}","ridge",m,{}))
    for depth in (2,3):
        m=HistGradientBoostingRegressor(max_depth=depth,learning_rate=.05,max_iter=180,l2_regularization=1.,random_state=19).fit(X,target);candidates.append((f"gbr_{depth}","gbr",m,{}))
    # group ridge with global fallback
    global_m=Ridge(alpha=1.).fit(X,target);gm={}
    for gg in sorted(set(g)):
        ids=g==gg
        if ids.sum()>=80:gm[str(gg)]=Ridge(alpha=2.).fit(X[ids],target[ids])
    candidates.append(("group_ridge","group",global_m,gm))
    best=None
    for name,kind,m,gm in candidates:
        temp=ResidualCorrector(kind,m,gm,1.,{"global":1.},True)
        raw=temp._base_pred(Xd,gd)
        for kappa in (.25,.5,1.,1.5):
            for lam in (.25,.5,.75,1.):
                corr=np.clip(lam*raw,-kappa*wd,kappa*wd);out=pd[:,0]+corr
                vals={cc:rmse(yd[cd==cc],out[cd==cc]) for cc in CONDITIONS}
                idbase=min(rmse(yd[cd=="id"],pd[cd=="id",0]),rmse(yd[cd=="id"],pd[cd=="id",3]))
                valid=vals["id"]<=1.01*idbase
                key=(0 if valid else 1,np.mean(list(vals.values())),vals["id"])
                if best is None or key<best[0]:best=(key,name,kind,m,gm,kappa,lam,vals,idbase)
    _,name,kind,m,gm,kappa,lam,vals,idbase=best
    # group-specific shrinkage chosen on development, with ID shield
    raw=ResidualCorrector(kind,m,gm,kappa,{"global":lam},True)._base_pred(Xd,gd);lams={"global":lam}
    for gg in sorted(set(gd)):
        ids=gd==gg
        if ids.sum()<40:continue
        bestg=(1e99,0.)
        for ll in (0.,.25,.5,.75,1.):
            out=pd[ids,0]+np.clip(ll*raw[ids],-kappa*wd[ids],kappa*wd[ids]);v=rmse(yd[ids],out)
            if v<bestg[0]:bestg=(v,ll)
        lams[str(gg)]=bestg[1]
    id_enabled=True
    ids=gd=="id";out=pd[ids,0]+np.clip(lams.get("id",lam)*raw[ids],-kappa*wd[ids],kappa*wd[ids]);id_enabled=rmse(yd[ids],out)<=1.01*idbase
    return ResidualCorrector(kind,m,gm,kappa,lams,id_enabled),{"selected":name,"kappa":kappa,"global_lambda":lam,"group_lambdas":lams,"id_enabled":id_enabled,"development_rmse":vals,"id_baseline":idbase}


def _fit_ranker(corrector,train,cal):
    X,y,p,g,w,c=_stack(train);pc=p[:,0]+corrector.predict(X,g,w);xr=np.column_stack((X,pc));target=np.log1p(np.abs(pc-y))
    model=HistGradientBoostingRegressor(max_depth=3,learning_rate=.05,max_iter=160,l2_regularization=1.,random_state=29).fit(xr,target)
    Xc,yc,pc0,gc,wc,cc=_stack(cal);pcorr=pc0[:,0]+corrector.predict(Xc,gc,wc);xrc=np.column_stack((Xc,pcorr));pred=np.maximum(0,np.expm1(model.predict(xrc)));res=np.abs(pcorr-yc)-pred
    q={"global":upper_order(res,.2)}
    for gg in sorted(set(gc)):
        ids=gc==gg
        if ids.sum()>=100:q[str(gg)]=upper_order(res[ids],.2)
    return ErrorRanker(model,q)


def run_experiment(output_dir,seeds=None):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);start=perf_counter();system=build_system();seeds=tuple(seeds or SEED_POOLS["confirmation"])
    train=_collect(system,SEED_POOLS["base_training"],80,100);dev=_collect(system,SEED_POOLS["development"],80,200);cal=_collect(system,SEED_POOLS["calibration"],100,300)
    corrector,train_info=_fit_correctors(train,dev);ranker=_fit_ranker(corrector,dev,cal)
    clock_rows=[];rep_rows=[];selective=[];decision=[];gaps=[];clock_gaps=[]
    for seed in seeds:
        for ci,c in enumerate(CONDITIONS):
            obs,truth=generate_data(160,91_000_000+seed*10000+ci,"nonlinear_clock",c)
            hard,clockpred,hardidx,_=_tri_clock(system,obs)
            # v8 hard uses neural except future guarded; tri uses compact ID/noise
            _,_,_,v8idx=__import__('pht_abc_pinn_v8.pht',fromlist=['_physical_hard'])._physical_hard(obs,system.param,system.neural,system.guarded,system.prior)
            v8hard=clockpred[np.arange(len(clockpred)),np.where(v8idx==2,2,np.where(v8idx==1,1,0))] if False else None
            # directly reconstruct v8 hard
            past=(np.max(obs.loads,axis=1)>.7)|(np.min(obs.loads,axis=1)<-.7);future=(~past)&((obs.future_load>.7)|(obs.future_load<-.7));v8hard=clockpred[np.arange(len(clockpred)),np.where(past,1,np.where(future,2,1))]
            oracle=clockpred[np.arange(len(clockpred)),np.argmin(np.abs(clockpred-truth.rul[:,None]),axis=1)]
            for name,p in {"v8_hard":v8hard,"tri_regime":hard,"oracle_all":oracle,"compact":clockpred[:,3],"guarded":clockpred[:,2],"neural":clockpred[:,1],"parametric":clockpred[:,0]}.items():clock_rows.append({"data_seed":seed,"condition":c,"method":name,"rmse":rmse(truth.rul,p),"mae":mae(truth.rul,p)})
            clock_gaps.append({"data_seed":seed,"condition":c,**decision_gap((v8hard-truth.rul)**2,(hard-truth.rul)**2,(oracle-truth.rul)**2)})
            pred,feat,groups=system.expert_predictions(obs);width=np.maximum(.25,np.std(pred,axis=1)+.25*np.abs(pred[:,3]-pred[:,0]));X=np.column_stack((feat,pred[:,1:]-pred[:,[0]],width));corr=corrector.predict(X,groups,width);sel=pred[:,0]+corr;oracle_idx=np.argmin(np.abs(pred-truth.rul[:,None]),axis=1);orac=pred[np.arange(len(pred)),oracle_idx]
            methods={"physical":pred[:,0],"residual_corrected":sel,"sensor":pred[:,1],"health":pred[:,2],"mixed":pred[:,3],"oracle_all":orac}
            for name,p in methods.items():rep_rows.append({"data_seed":seed,"condition":c,"method":name,"rmse":rmse(truth.rul,p),"mae":mae(truth.rul,p)})
            gaps.append({"data_seed":seed,"condition":c,**decision_gap((pred[:,0]-truth.rul)**2,(sel-truth.rul)**2,(orac-truth.rul)**2)})
            xr=np.column_stack((X,sel));eu=ranker.upper(xr,groups);score=ranker.score(xr);order=np.argsort(score)
            for cov in (1.,.9,.8,.7):
                keep=order[:max(1,int(np.ceil(cov*len(order))))];selective.append({"data_seed":seed,"condition":c,"coverage":cov,"rmse":rmse(truth.rul[keep],sel[keep]),"mae":mae(truth.rul[keep],sel[keep]),"mean_error_upper":float(np.mean(eu[keep])),"violation_rate":float(np.mean(np.abs(sel[keep]-truth.rul[keep])>eu[keep]))})
            for i in range(len(obs)):decision.append({"module":"pht","data_seed":seed,"condition":c,"case":i,"prediction":float(sel[i]),"physical":float(pred[i,0]),"truth":float(truth.rul[i]),"correction":float(corr[i]),"error_score":float(score[i]),"error_upper":float(eu[i]),"group":str(groups[i]),"oracle_expert":EXPERTS[int(oracle_idx[i])]})
    csv_write(out/'clock_metrics.csv',clock_rows);csv_write(out/'representation_metrics.csv',rep_rows);csv_write(out/'selective_metrics.csv',selective);csv_write(out/'decision_log.csv',decision);csv_write(out/'clock_gap.csv',clock_gaps);csv_write(out/'representation_gap.csv',gaps);dump_json(out/'training.json',train_info)
    result={"module":"pht_v9","clock":{"aggregate":aggregate(clock_rows,["condition","method"],["rmse","mae"]),"gaps":clock_gaps},"representation":{"aggregate":aggregate(rep_rows,["condition","method"],["rmse","mae"]),"selective":aggregate(selective,["condition","coverage"],["rmse","mae","mean_error_upper","violation_rate"]),"gaps":gaps},"training":train_info,"elapsed_seconds":perf_counter()-start,"limitations":["Frozen v8 base experts trained on prior disjoint pools; v9 trains only residual correction and error ranking.","Synthetic cumulative-exposure proxy, not full C-MAPSS or original PHT LSTM.","Observable groups are declared synthetic diagnostics; unknown shifts are not guaranteed."]}
    dump_json(out/'summary.json',result);return result
