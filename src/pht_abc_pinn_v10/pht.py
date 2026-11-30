"""v10 PHT standard-baseline benchmark and end-to-end tri-regime correction.

Synthetic benchmark only. The PHT-style two-stage LSTM is a faithful proxy for
benchmarking and is not claimed as a reproduction of the published PHT system.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import copy, math
import numpy as np
from scipy.special import ndtr
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from xgboost import XGBRegressor
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset

from pht_abc_pinn_v2.pht import Observations,generate_data
from pht_abc_pinn_v3.pht import posterior_with_evidence
from pht_abc_pinn_v8.pht import build_system
from pht_abc_pinn_v10.common import CONDITIONS,SEED_POOLS,seed_all,csv_write,dump_json,aggregate,rmse,mae,nasa_score,worst_decile,upper_order

HORIZONS=(5.,10.,20.)

@dataclass
class Pack:
    times:np.ndarray;loads:np.ndarray;sensor:np.ndarray;future:np.ndarray;rul:np.ndarray;tau:np.ndarray
    @property
    def n(self):return len(self.rul)

def _pack(seeds,n,condition,offset):
    xs=[]
    for s in seeds:
        o,t=generate_data(n,110_000_000+int(s)*10000+offset,"nonlinear_clock",condition)
        xs.append(Pack(o.times,o.loads,o.sensor,o.future_load,t.rul,t.tau))
    return Pack(*(np.concatenate([getattr(x,k) for x in xs]) for k in ("times","loads","sensor","future","rul","tau")))

def _seq(p,plan=True):
    t=p.times/np.maximum(p.times[:,-1:],1e-8);l=np.column_stack((p.loads[:,0],p.loads));ds=np.column_stack((np.zeros(p.n),np.diff(p.sensor,axis=1)))
    x=np.stack((p.sensor,l,t,ds),axis=2).astype(np.float32);planx=p.future[:,None].astype(np.float32) if plan else np.zeros((p.n,0),np.float32)
    return x,planx

def _tabular(p,plan=True):
    s=p.sensor;l=p.loads;t=p.times;recent=np.mean(np.diff(s[:,-4:],axis=1),axis=1);slope=np.sum((t-t.mean(1,keepdims=True))*(s-s.mean(1,keepdims=True)),axis=1)/np.maximum(np.sum((t-t.mean(1,keepdims=True))**2,axis=1),1e-9)
    parts=[s,l,t,s[:,-1,None],s.mean(1)[:,None],s.std(1)[:,None],s.min(1)[:,None],s.max(1)[:,None],slope[:,None],recent[:,None],(s[:,-1]-s[:,0])[:,None],t[:,-1,None]]
    if plan:parts.append(p.future[:,None])
    return np.column_stack(parts).astype(np.float32)

def _linear_pred(train,p):
    t=train.times;s=train.sensor;X=np.column_stack((s[:,-1],np.mean(np.diff(s,axis=1)/np.diff(t,axis=1),axis=1),train.future,t[:,-1]));m=Ridge(alpha=1.).fit(X,train.rul)
    tt=p.times;ss=p.sensor;xp=np.column_stack((ss[:,-1],np.mean(np.diff(ss,axis=1)/np.diff(tt,axis=1),axis=1),p.future,tt[:,-1]));return np.maximum(0,m.predict(xp))

class SeqNet(nn.Module):
    def __init__(self,kind,channels,plan_dim,hidden=48,dropout=.1):
        super().__init__();self.kind=kind
        if kind in ("lstm","gru"):
            R=nn.LSTM if kind=="lstm" else nn.GRU;self.body=R(channels,hidden,batch_first=True,num_layers=1);rep=hidden
        elif kind=="cnn1d":
            self.body=nn.Sequential(nn.Conv1d(channels,hidden,3,padding=1),nn.ReLU(),nn.Conv1d(hidden,hidden,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool1d(1));rep=hidden
        elif kind=="transformer":
            self.proj=nn.Linear(channels,hidden);layer=nn.TransformerEncoderLayer(hidden,4,hidden*2,dropout=dropout,batch_first=True,activation="gelu");self.body=nn.TransformerEncoder(layer,2);self.pos=nn.Parameter(torch.zeros(1,8,hidden));rep=hidden
        else:raise ValueError(kind)
        self.head=nn.Sequential(nn.Linear(rep+plan_dim,hidden),nn.ReLU(),nn.Dropout(dropout),nn.Linear(hidden,1))
    def forward(self,x,plan):
        if self.kind in ("lstm","gru"):z,_=self.body(x);z=z[:,-1]
        elif self.kind=="cnn1d":z=self.body(x.transpose(1,2)).squeeze(-1)
        else:z=self.body(self.proj(x)+self.pos[:,:x.shape[1]]).mean(1)
        return self.head(torch.cat((z,plan),1)).squeeze(1)

class HealthNet(nn.Module):
    def __init__(self,channels,hidden=48):super().__init__();self.r=nn.LSTM(channels,hidden,batch_first=True);self.h=nn.Sequential(nn.Linear(hidden,hidden),nn.ReLU(),nn.Linear(hidden,1))
    def forward(self,x):z,_=self.r(x);return self.h(z[:,-1]).squeeze(1)

@dataclass
class TorchPredictor:
    model:nn.Module;mean:np.ndarray;std:np.ndarray;ymean:float;ystd:float;plan:bool;kind:str;train_seconds:float
    def predict(self,p):
        x,pl=_seq(p,self.plan);x=(x-self.mean)/self.std
        with torch.no_grad():z=self.model(torch.tensor(x),torch.tensor(pl)).numpy()*self.ystd+self.ymean
        return np.maximum(0,z)

def _train_seq(kind,train,dev,plan,hidden,dropout,seed=17,max_epochs=35):
    seed_all(seed);x,pl=_seq(train,plan);xd,pld=_seq(dev,plan);mean=x.mean((0,1),keepdims=True);std=x.std((0,1),keepdims=True)+1e-6;x=(x-mean)/std;xd=(xd-mean)/std;ym=float(train.rul.mean());ys=float(train.rul.std()+1e-6);y=(train.rul-ym)/ys
    model=SeqNet(kind,x.shape[2],pl.shape[1],hidden,dropout);opt=torch.optim.AdamW(model.parameters(),lr=2e-3,weight_decay=1e-4);lossfn=nn.HuberLoss();loader=DataLoader(TensorDataset(torch.tensor(x),torch.tensor(pl),torch.tensor(y,dtype=torch.float32)),64,shuffle=True,generator=torch.Generator().manual_seed(seed));best=(1e99,None,0);pat=0;t0=perf_counter()
    for ep in range(max_epochs):
        model.train()
        for xb,pb,yb in loader:opt.zero_grad();loss=lossfn(model(xb,pb),yb);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
        model.eval()
        with torch.no_grad():pr=model(torch.tensor(xd),torch.tensor(pld)).numpy()*ys+ym
        v=rmse(dev.rul,pr)
        if v<best[0]-1e-5:best=(v,copy.deepcopy(model.state_dict()),ep);pat=0
        else:pat+=1
        if pat>=5:break
    model.load_state_dict(best[1]);return TorchPredictor(model,mean,std,ym,ys,plan,kind,perf_counter()-t0),best[0]

@dataclass
class PHTProxy:
    health:HealthNet;mean:np.ndarray;std:np.ndarray;head:object;train_seconds:float
    def predict(self,p):
        x,_=_seq(p,True);x=(x-self.mean)/self.std
        with torch.no_grad():h=np.exp(self.health(torch.tensor(x)).numpy())
        feat=np.column_stack((h,p.sensor[:,-1],p.sensor.mean(1),p.sensor.std(1),p.future,p.times[:,-1]));return np.maximum(0,self.head.predict(feat))

def _train_pht_proxy(train,dev,seed=17):
    seed_all(seed);x,_=_seq(train,True);xd,_=_seq(dev,True);mean=x.mean((0,1),keepdims=True);std=x.std((0,1),keepdims=True)+1e-6;x=(x-mean)/std;xd=(xd-mean)/std;target=np.log(np.maximum(train.tau[:,-1],1e-6));td=np.log(np.maximum(dev.tau[:,-1],1e-6));m=HealthNet(x.shape[2],48);opt=torch.optim.AdamW(m.parameters(),lr=2e-3);loader=DataLoader(TensorDataset(torch.tensor(x),torch.tensor(target,dtype=torch.float32)),64,shuffle=True,generator=torch.Generator().manual_seed(seed));best=(1e99,None);pat=0;t0=perf_counter()
    for ep in range(35):
        m.train()
        for xb,yb in loader:opt.zero_grad();loss=nn.functional.mse_loss(m(xb),yb);loss.backward();opt.step()
        m.eval()
        with torch.no_grad():v=float(nn.functional.mse_loss(m(torch.tensor(xd)),torch.tensor(td,dtype=torch.float32)))
        if v<best[0]-1e-6:best=(v,copy.deepcopy(m.state_dict()));pat=0
        else:pat+=1
        if pat>=5:break
    m.load_state_dict(best[1])
    with torch.no_grad():h=np.exp(m(torch.tensor(x)).numpy());hd=np.exp(m(torch.tensor(xd)).numpy())
    f=np.column_stack((h,train.sensor[:,-1],train.sensor.mean(1),train.sensor.std(1),train.future,train.times[:,-1]));fd=np.column_stack((hd,dev.sensor[:,-1],dev.sensor.mean(1),dev.sensor.std(1),dev.future,dev.times[:,-1]));heads=[]
    for a in (.1,1.,10.,100.):z=Ridge(alpha=a).fit(f,train.rul);heads.append((rmse(dev.rul,z.predict(fd)),z))
    head=min(heads,key=lambda z:z[0])[1];return PHTProxy(m,mean,std,head,perf_counter()-t0),min(x[0] for x in heads)

@dataclass
class SkPredictor:
    model:object;plan:bool;train_seconds:float
    def predict(self,p):return np.maximum(0,self.model.predict(_tabular(p,self.plan)))

def _train_xgb(train,dev,plan):
    X=_tabular(train,plan);Xd=_tabular(dev,plan);grid=[];t0=perf_counter()
    for depth in (2,3):
        for n in (80,160):
            m=XGBRegressor(n_estimators=n,max_depth=depth,learning_rate=.04,subsample=.9,colsample_bytree=.9,reg_lambda=2.,objective="reg:squarederror",n_jobs=1,random_state=17);m.fit(X,train.rul,verbose=False);grid.append((rmse(dev.rul,m.predict(Xd)),m))
    best=min(grid,key=lambda z:z[0]);return SkPredictor(best[1],plan,perf_counter()-t0),best[0]

def _tri_predictions(system,p):
    obs=Observations(p.times,p.loads,p.sensor,p.future,0.01);vals=[]
    for clock in (system.param,system.neural,system.guarded,system.compact):vals.append(posterior_with_evidence(obs,clock,system.prior,order=32)["rul"])
    pred=np.column_stack(vals);past=(np.max(p.loads,1)>.7)|(np.min(p.loads,1)<-.7);future=(~past)&((p.future>.7)|(p.future<-.7));tri=pred[np.arange(p.n),np.where(past,1,np.where(future,2,3))];hard=pred[np.arange(p.n),np.where(past,1,np.where(future,2,1))];return hard,tri,pred

def _expert_features(system,p,tri):
    obs=Observations(p.times,p.loads,p.sensor,p.future,0.01);pred,feat,groups=system.expert_predictions(obs);width=np.maximum(.25,np.std(pred,1)+.25*np.abs(pred[:,3]-tri));X=np.column_stack((feat,pred-tri[:,None],width));return pred,X,groups,width

@dataclass
class TriResidual:
    model:object;kappa:float;declared:bool
    def predict(self,system,p,tri):
        _,X,_,w=_expert_features(system,p,tri);c=np.clip(self.model.predict(X),-self.kappa*w,self.kappa*w);return np.maximum(0,tri+c),c,X,w

def _train_tri_residual(system,train_packs,dev_packs,declared):
    def stack(packs):
        xx=[];yy=[];tt=[];ww=[];cc=[]
        for c,p in packs:
            _,tri,_=_tri_predictions(system,p);_,X,_,w=_expert_features(system,p,tri);xx.append(X);yy.append(p.rul-tri);tt.append(tri);ww.append(w);cc.append(np.array([c]*p.n,object))
        return np.vstack(xx),np.concatenate(yy),np.concatenate(tt),np.concatenate(ww),np.concatenate(cc)
    use=[x for x in train_packs if declared or x[0]=="id"];X,y,t,w,c=stack(use);Xd,yd,td,wd,cd=stack(dev_packs);cand=[]
    for depth in (2,3):
        m=HistGradientBoostingRegressor(max_depth=depth,learning_rate=.05,max_iter=110,l2_regularization=2.,random_state=41).fit(X,y);raw=m.predict(Xd)
        for k in (.25,.5,1.):
            out=td+np.clip(raw,-k*wd,k*wd);vals=[rmse((yd+td)[cd==z],out[cd==z]) for z in CONDITIONS];cand.append((np.mean(vals),max(vals),depth,k,m,vals))
    b=min(cand,key=lambda z:(z[0],z[1]));return TriResidual(b[4],b[3],declared),{"depth":b[2],"kappa":b[3],"dev_rmse":dict(zip(CONDITIONS,b[5]))}

@dataclass
class ErrorRanker:
    model:object;q:dict
    def score(self,X,pred):return np.maximum(0,np.expm1(self.model.predict(np.column_stack((X,pred)))))
    def interval(self,X,pred,groups):
        s=self.score(X,pred);return np.array([s[i]+self.q.get(str(g),self.q["global"]) for i,g in enumerate(groups)])

def _fit_ranker(system,corrector,dev_packs,cal_packs):
    def stack(packs):
        Xs=[];ps=[];ys=[];gs=[]
        for c,p in packs:
            _,tri,_=_tri_predictions(system,p);pred,_,X,_=corrector.predict(system,p,tri);_,_,g,_=_expert_features(system,p,tri);Xs.append(X);ps.append(pred);ys.append(p.rul);gs.append(g)
        return np.vstack(Xs),np.concatenate(ps),np.concatenate(ys),np.concatenate(gs)
    X,p,y,g=stack(dev_packs);m=Ridge(alpha=5.).fit(np.column_stack((X,p)),np.log1p(np.abs(p-y)));Xc,pc,yc,gc=stack(cal_packs);s=np.maximum(0,np.expm1(m.predict(np.column_stack((Xc,pc)))));r=np.abs(pc-yc)-s;q={"global":upper_order(r,.2)}
    for gg in sorted(set(gc)):
        ids=gc==gg
        if ids.sum()>=100:q[str(gg)]=upper_order(r[ids],.2)
    return ErrorRanker(m,q)

def _gaussian_metrics(y,p,sigma):
    out={}
    for h in HORIZONS:
        prob=ndtr((h-p)/max(sigma,1e-6));event=(y<=h).astype(float);out[f"brier_{int(h)}"]=float(np.mean((prob-event)**2))
    return out

def run_experiment(output_dir,seeds=None):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);t0=perf_counter();seeds=tuple(seeds or SEED_POOLS["confirmation"]);system=build_system();train=_pack(SEED_POOLS["training"],80,"id",1);dev=_pack(SEED_POOLS["development"],50,"id",2);models={};training=[]
    m,v=_train_xgb(train,dev,True);models["xgboost"]=m;training.append({"method":"xgboost","dev_rmse":v,"seconds":m.train_seconds});mh,vh=_train_xgb(train,dev,False);models["xgboost_history"]=mh;training.append({"method":"xgboost_history","dev_rmse":vh,"seconds":mh.train_seconds})
    for kind in ("lstm","gru","cnn1d","transformer"):
        cand=[]
        for hidden in (32,48):mm,vv=_train_seq(kind,train,dev,True,hidden,.1);cand.append((vv,mm,hidden))
        b=min(cand,key=lambda z:z[0]);models[kind]=b[1];training.append({"method":kind,"dev_rmse":b[0],"hidden":b[2],"seconds":sum(z[1].train_seconds for z in cand)})
    h_cand=[]
    for hidden in (32,48):h_cand.append((*_train_seq("lstm",train,dev,False,hidden,.1),hidden))
    bh=min(h_cand,key=lambda z:z[1]);models["lstm_history"]=bh[0];training.append({"method":"lstm_history","dev_rmse":bh[1],"hidden":bh[2],"seconds":sum(z[0].train_seconds for z in h_cand)})
    pp,pv=_train_pht_proxy(train,dev);models["pht_proxy_lstm"]=pp;training.append({"method":"pht_proxy_lstm","dev_rmse":pv,"seconds":pp.train_seconds})
    trpacks=[(c,_pack(SEED_POOLS["training"],40,c,100+i)) for i,c in enumerate(CONDITIONS)];dvpacks=[(c,_pack(SEED_POOLS["development"],40,c,200+i)) for i,c in enumerate(CONDITIONS)];calpacks=[(c,_pack(SEED_POOLS["calibration"],60,c,300+i)) for i,c in enumerate(CONDITIONS)]
    rid,info_id=_train_tri_residual(system,trpacks,dvpacks,False);rdecl,info_decl=_train_tri_residual(system,trpacks,dvpacks,True);ranker=_fit_ranker(system,rid,dvpacks,calpacks)
    methods=("mean_rul","linear_trend","xgboost","xgboost_history","lstm","lstm_history","gru","cnn1d","transformer","pht_proxy_lstm","parametric_posterior","neural_posterior","guarded_posterior","hard_router","tri_regime","tri_residual_idonly","tri_residual_declared","oracle_expert");sigmas={m:{} for m in methods}
    for c,p in calpacks:
        hard,tri,clocks=_tri_predictions(system,p);preds={"mean_rul":np.full(p.n,train.rul.mean()),"linear_trend":_linear_pred(train,p)};preds.update({k:v.predict(p) for k,v in models.items()});preds.update({"parametric_posterior":clocks[:,0],"neural_posterior":clocks[:,1],"guarded_posterior":clocks[:,2],"hard_router":hard,"tri_regime":tri});preds["tri_residual_idonly"]=rid.predict(system,p,tri)[0];preds["tri_residual_declared"]=rdecl.predict(system,p,tri)[0];allcand=np.column_stack((clocks,preds["xgboost"],preds["lstm"],preds["gru"],preds["pht_proxy_lstm"],preds["tri_residual_idonly"]));preds["oracle_expert"]=allcand[np.arange(p.n),np.argmin(np.abs(allcand-p.rul[:,None]),1)]
        for m in methods:sigmas[m][c]=float(np.sqrt(np.mean((preds[m]-p.rul)**2))+1e-6)
    rows=[];selective=[];decisions=[]
    for seed in seeds:
        for ci,c in enumerate(CONDITIONS):
            p=_pack((seed,),100,c,400+ci);hard,tri,clocks=_tri_predictions(system,p);preds={"mean_rul":np.full(p.n,train.rul.mean()),"linear_trend":_linear_pred(train,p)};preds.update({k:v.predict(p) for k,v in models.items()});preds.update({"parametric_posterior":clocks[:,0],"neural_posterior":clocks[:,1],"guarded_posterior":clocks[:,2],"hard_router":hard,"tri_regime":tri});ridp,corr,X,w=rid.predict(system,p,tri);rdp=rdecl.predict(system,p,tri)[0];preds["tri_residual_idonly"]=ridp;preds["tri_residual_declared"]=rdp;allcand=np.column_stack((clocks,preds["xgboost"],preds["lstm"],preds["gru"],preds["pht_proxy_lstm"],ridp));preds["oracle_expert"]=allcand[np.arange(p.n),np.argmin(np.abs(allcand-p.rul[:,None]),1)]
            for m in methods:
                pr=preds[m];rows.append({"data_seed":seed,"condition":c,"method":m,"rmse":rmse(p.rul,pr),"mae":mae(p.rul,pr),"nasa_score":nasa_score(p.rul,pr),"worst_decile":worst_decile(p.rul,pr),**_gaussian_metrics(p.rul,pr,sigmas[m][c])})
            _,_,groups,_=_expert_features(system,p,tri);score=ranker.score(X,ridp);upper=ranker.interval(X,ridp,groups);order=np.argsort(score)
            for cov in (1.,.9,.8,.7):
                keep=order[:max(1,int(math.ceil(cov*p.n)))];selective.append({"data_seed":seed,"condition":c,"coverage":cov,"rmse":rmse(p.rul[keep],ridp[keep]),"mae":mae(p.rul[keep],ridp[keep]),"violation_rate":float(np.mean(np.abs(ridp[keep]-p.rul[keep])>upper[keep]))})
            for i in range(p.n):decisions.append({"module":"pht","data_seed":seed,"condition":c,"case":i,"tri":float(tri[i]),"proposed":float(ridp[i]),"declared_assisted":float(rdp[i]),"truth":float(p.rul[i]),"correction":float(corr[i]),"error_score":float(score[i]),"error_upper":float(upper[i]),"group":str(groups[i])})
    csv_write(out/"metrics.csv",rows);csv_write(out/"selective.csv",selective);csv_write(out/"decision_log.csv",decisions);dump_json(out/"training.json",{"standard":training,"tri_residual_idonly":info_id,"tri_residual_declared":info_decl,"claim_boundary":"tri_residual_declared uses labeled declared-shift training and is not the primary fair OOD comparison."})
    result={"module":"pht_v10","aggregate":aggregate(rows,["condition","method"],["rmse","mae","nasa_score","worst_decile","brier_5","brier_10","brier_20"]),"selective":aggregate(selective,["condition","coverage"],["rmse","mae","violation_rate"]),"training":training,"residual_info":{"idonly":info_id,"declared":info_decl},"elapsed_seconds":perf_counter()-t0,"limitations":["Synthetic cumulative-exposure benchmark, not C-MAPSS.","pht_proxy_lstm is a synthetic two-stage proxy, not a reproduction of the published PHT implementation.","Declared-shift-assisted correction is separated from the fair ID-only primary comparison."]};dump_json(out/"summary.json",result);return result
