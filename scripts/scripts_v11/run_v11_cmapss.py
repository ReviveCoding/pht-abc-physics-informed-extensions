from __future__ import annotations
import argparse, json, math, random, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SENSORS=[f's{i}' for i in range(1,22)]
COLS=['unit','cycle','op1','op2','op3']+SENSORS
SEQ=30
CAP=125.0
SEED=20261129

def seed_all(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.set_num_threads(1)

def read_subset(root, fd):
    tr=pd.read_csv(root/f'train_{fd}.txt',sep=r'\s+',header=None,names=COLS)
    te=pd.read_csv(root/f'test_{fd}.txt',sep=r'\s+',header=None,names=COLS)
    rul=pd.read_csv(root/f'RUL_{fd}.txt',sep=r'\s+',header=None).iloc[:,0].to_numpy(float)
    mx=tr.groupby('unit').cycle.max(); tr['rul']=tr.apply(lambda r: mx.loc[r.unit]-r.cycle,axis=1).clip(upper=CAP)
    return tr,te,rul

def split_units(df, seed=SEED):
    units=np.array(sorted(df.unit.unique())); rng=np.random.default_rng(seed); rng.shuffle(units)
    n=len(units); ndev=max(1,int(round(.18*n)))
    return set(units[ndev:]),set(units[:ndev])

def fit_preprocessor(train, train_units):
    z=train[train.unit.isin(train_units)]
    var=z[SENSORS].var(); sensors=list(var[var>1e-8].index)
    features=['op1','op2','op3']+sensors
    scaler=StandardScaler().fit(z[features])
    return features,scaler

def transform_df(df, features, scaler):
    out=df.copy(); out[features]=out[features].astype(float); out[features]=scaler.transform(out[features]); return out

def pad_seq(a, length=SEQ):
    if len(a)>=length:return a[-length:]
    return np.vstack([np.repeat(a[:1],length-len(a),axis=0),a])

def samples(df, features, units, stride=5, include_all=True):
    xs=[]; ys=[]; hs=[]; meta=[]
    for u in sorted(units):
        g=df[df.unit==u].sort_values('cycle'); a=g[features].to_numpy(np.float32); y=g.rul.to_numpy(np.float32)
        maxcy=float(g.cycle.max()); ends=list(range(min(SEQ,len(g)),len(g)+1,stride)) if include_all else [len(g)]
        if not ends or ends[-1]!=len(g):ends.append(len(g))
        for e in ends:
            xs.append(pad_seq(a[:e])); ys.append(y[e-1]); hs.append(float(g.cycle.iloc[e-1]/maxcy)); meta.append((int(u),int(g.cycle.iloc[e-1])))
    return np.asarray(xs,np.float32),np.asarray(ys,np.float32),np.asarray(hs,np.float32),meta

def test_samples(df, ruls, features, condition='clean'):
    xs=[]; ys=[]; meta=[]; rng=np.random.default_rng(SEED+hash(condition)%10000)
    for i,u in enumerate(sorted(df.unit.unique())):
        g=df[df.unit==u].sort_values('cycle'); a=g[features].to_numpy(np.float32); extra=0
        if condition=='short' and len(a)>20:
            cut=min(20,max(1,len(a)//5)); a=a[:-cut]; extra=cut
        x=pad_seq(a)
        if condition=='noisy': x=x+rng.normal(0,.12,x.shape).astype(np.float32)
        elif condition=='missing':
            cols=np.arange(3,x.shape[1]); miss=cols[(np.arange(len(cols))+i)%5==0]; x[:,miss]=0
        xs.append(x); ys.append(min(CAP,float(ruls[i]+extra))); meta.append((int(u),len(a)))
    return np.asarray(xs,np.float32),np.asarray(ys,np.float32),meta

def tab_features(X):
    last=X[:,-1]; mean=X.mean(1); std=X.std(1); slope=np.mean(np.diff(X,axis=1),axis=1); recent=np.mean(np.diff(X[:,-6:],axis=1),axis=1)
    return np.concatenate([last,mean,std,slope,recent],1)

def nasa(y,p):
    d=p-y; return float(np.sum(np.where(d<0,np.exp(-d/13)-1,np.exp(d/10)-1)))

def metrics(y,p):
    e=p-y
    return {'rmse':float(np.sqrt(np.mean(e*e))),'mae':float(np.mean(np.abs(e))),'nasa_sum':nasa(y,p),'nasa_mean':nasa(y,p)/len(y)}

class RNN(nn.Module):
    def __init__(self,kind,d,h=48):
        super().__init__(); R=nn.LSTM if kind=='lstm' else nn.GRU; self.r=R(d,h,batch_first=True); self.h=nn.Sequential(nn.Linear(h,h),nn.ReLU(),nn.Linear(h,1))
    def forward(self,x): z,_=self.r(x); return self.h(z[:,-1]).squeeze(1)

def train_rnn(kind,X,y,Xd,yd,seed,max_epochs=22):
    seed_all(seed); ym=float(y.mean()); ys=float(y.std()+1e-6); model=RNN(kind,X.shape[2]); opt=torch.optim.AdamW(model.parameters(),lr=2e-3,weight_decay=1e-4); lossfn=nn.HuberLoss()
    loader=DataLoader(TensorDataset(torch.tensor(X),torch.tensor((y-ym)/ys)),128,shuffle=True,generator=torch.Generator().manual_seed(seed)); best=(1e99,None); pat=0
    for ep in range(max_epochs):
        model.train()
        for xb,yb in loader: opt.zero_grad(); loss=lossfn(model(xb),yb); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),5); opt.step()
        model.eval()
        with torch.no_grad(): pr=model(torch.tensor(Xd)).numpy()*ys+ym
        v=np.sqrt(np.mean((pr-yd)**2))
        if v<best[0]-1e-5: best=(v,{k:vv.detach().clone() for k,vv in model.state_dict().items()}); pat=0
        else: pat+=1
        if pat>=4: break
    model.load_state_dict(best[1]); return model,ym,ys,float(best[0])

def pred_rnn(pack,X):
    m,ym,ys,_=pack; m.eval();
    with torch.no_grad(): return np.maximum(0,m(torch.tensor(X)).numpy()*ys+ym)

def train_health_proxy(X,h,y,Xd,hd,yd,seed):
    seed_all(seed); model=RNN('gru',X.shape[2],32); opt=torch.optim.AdamW(model.parameters(),lr=2e-3); loader=DataLoader(TensorDataset(torch.tensor(X),torch.tensor(h)),128,shuffle=True,generator=torch.Generator().manual_seed(seed)); best=(1e99,None); pat=0
    for ep in range(18):
        model.train()
        for xb,hb in loader: opt.zero_grad(); loss=nn.functional.mse_loss(torch.sigmoid(model(xb)),hb); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad(): v=float(nn.functional.mse_loss(torch.sigmoid(model(torch.tensor(Xd))),torch.tensor(hd)))
        if v<best[0]-1e-6: best=(v,{k:vv.detach().clone() for k,vv in model.state_dict().items()}); pat=0
        else:pat+=1
        if pat>=4:break
    model.load_state_dict(best[1]); model.eval()
    with torch.no_grad(): hp=torch.sigmoid(model(torch.tensor(X))).numpy(); hpd=torch.sigmoid(model(torch.tensor(Xd))).numpy()
    ridge=Ridge(alpha=1.).fit(np.column_stack([hp,tab_features(X)]),y)
    return model,ridge

def pred_health(pack,X):
    model,ridge=pack; model.eval();
    with torch.no_grad(): hp=torch.sigmoid(model(torch.tensor(X))).numpy()
    return np.maximum(0,ridge.predict(np.column_stack([hp,tab_features(X)])))

def fit_gate(dev_clean,dev_noisy,ydev,p_main_clean,p_main_noisy,p_xgb_clean,p_xgb_noisy):
    X=np.concatenate([dev_clean,dev_noisy]); pm=np.concatenate([p_main_clean,p_main_noisy]); px=np.concatenate([p_xgb_clean,p_xgb_noisy]); y=np.concatenate([ydev,ydev])
    noise=np.mean(np.abs(np.diff(X,axis=1)),axis=(1,2)); best=None
    for q in np.linspace(.35,.95,25):
        th=float(np.quantile(noise,q)); pr=np.where(noise>=th,px,pm); m=metrics(y,pr)['rmse']; key=(m,q,th)
        if best is None or key<best:best=key
    return {'rmse':best[0],'quantile':best[1],'threshold':best[2]}

def bootstrap_ci(y,p,n=800,seed=17):
    rng=np.random.default_rng(seed); vals=[]
    for _ in range(n):
        ix=rng.integers(0,len(y),len(y)); vals.append(metrics(y[ix],p[ix])['rmse'])
    return [float(np.quantile(vals,.025)),float(np.quantile(vals,.975))]

def run_subset(root,fd,out):
    seed_all(); tr,te,rul=read_subset(root,fd); train_units,dev_units=split_units(tr,SEED+int(fd[-1])); features,scaler=fit_preprocessor(tr,train_units); trn=transform_df(tr,features,scaler); ten=transform_df(te,features,scaler)
    X,y,h,_=samples(trn,features,train_units,stride=5); Xd,yd,hd,_=samples(trn,features,dev_units,stride=3)
    rng=np.random.default_rng(SEED); maxn=8000
    if len(X)>maxn:
        ix=rng.choice(len(X),maxn,replace=False); X,y,h=X[ix],y[ix],h[ix]
    t0=time.time(); xgb=XGBRegressor(n_estimators=220,max_depth=3,learning_rate=.035,subsample=.9,colsample_bytree=.9,reg_lambda=3,n_jobs=4,random_state=SEED,objective='reg:squarederror').fit(tab_features(X),y); tx=time.time()-t0
    lstm=train_rnn('lstm',X,y,Xd,yd,SEED+1); gru=train_rnn('gru',X,y,Xd,yd,SEED+2); pht=train_health_proxy(X,h,y,Xd,hd,yd,SEED+3)
    pdev={'xgboost':np.maximum(0,xgb.predict(tab_features(Xd))),'lstm':pred_rnn(lstm,Xd),'gru':pred_rnn(gru,Xd),'pht_proxy':pred_health(pht,Xd)}
    clean_dev=Xd; noisy_dev=Xd+np.random.default_rng(SEED+4).normal(0,.12,Xd.shape).astype(np.float32)
    best_main=min(('gru','pht_proxy'),key=lambda k:metrics(yd,pdev[k])['rmse']); pmain_noisy=pred_rnn(gru,noisy_dev) if best_main=='gru' else pred_health(pht,noisy_dev); px_noisy=np.maximum(0,xgb.predict(tab_features(noisy_dev)))
    gate=fit_gate(clean_dev,noisy_dev,yd,pdev[best_main],pmain_noisy,pdev['xgboost'],px_noisy)
    rows=[]; predictions={}
    for cond in ('clean','noisy','missing','short'):
        Xt,yt,meta=test_samples(ten,rul,features,cond); preds={'xgboost':np.maximum(0,xgb.predict(tab_features(Xt))),'lstm':pred_rnn(lstm,Xt),'gru':pred_rnn(gru,Xt),'pht_proxy':pred_health(pht,Xt)}
        noise=np.mean(np.abs(np.diff(Xt,axis=1)),axis=(1,2)); preds['noise_gate']=np.where(noise>=gate['threshold'],preds['xgboost'],preds[best_main])
        for name,p in preds.items():
            m=metrics(yt,p); m.update({'dataset':fd,'condition':cond,'method':name,'n_units':len(yt),'rmse_ci95':bootstrap_ci(yt,p,seed=SEED+len(rows))}); rows.append(m)
        predictions[cond]={'truth':yt.tolist(),**{k:v.tolist() for k,v in preds.items()}}
    return {'dataset':fd,'features':features,'train_units':len(train_units),'dev_units':len(dev_units),'test_units':len(rul),'train_samples':len(X),'best_main':best_main,'gate':gate,'training_seconds':{'xgboost':tx,'lstm':lstm[3],'gru':gru[3]},'rows':rows,'predictions':predictions}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',required=True); ap.add_argument('--out',required=True); ap.add_argument('--subsets',default='FD001,FD002,FD003,FD004'); args=ap.parse_args(); root=Path(args.data); out=Path(args.out); out.mkdir(parents=True,exist_ok=True); allres=[]
    for fd in args.subsets.split(','):
        print('RUN',fd,flush=True); r=run_subset(root,fd.strip(),out); allres.append(r); (out/f'{fd}_summary.json').write_text(json.dumps(r,indent=2),encoding='utf-8'); print('DONE',fd,flush=True)
    summary={'scope':'Official NASA C-MAPSS data; one fixed training fit per subset with unit bootstrap confidence intervals. PHT proxy is not the published PHT reproduction.','results':allres}; (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
if __name__=='__main__':main()
