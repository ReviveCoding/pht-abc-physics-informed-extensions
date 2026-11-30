from __future__ import annotations
import json, math, os, random, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

BASE='https://raw.githubusercontent.com/DemetraAS/C-MAPSS/main'
FDS=('FD001','FD002','FD003','FD004')
SEEDS=(1201,1202,1203)
SENSORS=[f's{i}' for i in range(1,22)]
COLS=['unit','cycle','op1','op2','op3']+SENSORS
SEQ=30; CAP=125.0

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(1)

def download(root:Path):
    root.mkdir(parents=True,exist_ok=True)
    for fd in FDS:
        for name in (f'train_{fd}.txt',f'test_{fd}.txt',f'RUL_{fd}.txt'):
            p=root/name
            if not p.exists(): urllib.request.urlretrieve(f'{BASE}/{name}',p)

def read_subset(root,fd):
    tr=pd.read_csv(root/f'train_{fd}.txt',sep=r'\s+',header=None,names=COLS)
    te=pd.read_csv(root/f'test_{fd}.txt',sep=r'\s+',header=None,names=COLS)
    rul=pd.read_csv(root/f'RUL_{fd}.txt',sep=r'\s+',header=None).iloc[:,0].to_numpy(float)
    mx=tr.groupby('unit').cycle.max(); tr['rul']=tr.apply(lambda r:mx.loc[r.unit]-r.cycle,axis=1).clip(upper=CAP)
    return tr,te,rul

def split_units(df,seed):
    u=np.array(sorted(df.unit.unique()));rng=np.random.default_rng(seed);rng.shuffle(u);n=max(1,int(round(.2*len(u))))
    return set(u[n:]),set(u[:n])

def prep(tr,units):
    z=tr[tr.unit.isin(units)]; var=z[SENSORS].var(); sens=list(var[var>1e-8].index); f=['op1','op2','op3']+sens
    sc=StandardScaler().fit(z[f].astype(float)); return f,sc

def transform(df,f,sc):
    x=df.copy();x.loc[:,f]=sc.transform(x[f].astype(float));return x

def pad(a,n=SEQ):
    if len(a)>=n:return a[-n:]
    return np.vstack([np.repeat(a[:1],n-len(a),0),a])

def train_samples(df,f,units,stride=6,maxn=3000,seed=0):
    xs=[];ys=[];hs=[];cycles=[]
    for u in sorted(units):
        g=df[df.unit==u].sort_values('cycle');a=g[f].to_numpy(np.float32);y=g.rul.to_numpy(np.float32);mx=float(g.cycle.max())
        ends=list(range(min(SEQ,len(g)),len(g)+1,stride));
        if not ends or ends[-1]!=len(g):ends.append(len(g))
        for e in ends:xs.append(pad(a[:e]));ys.append(y[e-1]);hs.append(float(g.cycle.iloc[e-1]/mx));cycles.append(float(g.cycle.iloc[e-1]))
    X=np.asarray(xs,np.float32);Y=np.asarray(ys,np.float32);H=np.asarray(hs,np.float32);C=np.asarray(cycles,np.float32)
    if len(X)>maxn:
        ix=np.random.default_rng(seed).choice(len(X),maxn,False);X,Y,H,C=X[ix],Y[ix],H[ix],C[ix]
    return X,Y,H,C

def test_samples(df,ruls,f,condition,seed):
    xs=[];ys=[];rat=[];cycles=[];rng=np.random.default_rng(seed)
    for i,u in enumerate(sorted(df.unit.unique())):
        g=df[df.unit==u].sort_values('cycle');a=g[f].to_numpy(np.float32);orig=len(a);extra=0
        if condition=='short' and len(a)>20:
            cut=min(max(4,len(a)//4),20);a=a[:-cut];extra=cut
        x=pad(a)
        if condition=='noisy':x=x+rng.normal(0,.15,x.shape).astype(np.float32)
        elif condition=='missing':
            start=3 if x.shape[1]>6 else 0; idx=np.arange(start,x.shape[1]); miss=idx[(np.arange(len(idx))+i)%4==0];x[:,miss]=0.
        elif condition=='opshift':x[:,:3]+=1.5
        xs.append(x);ys.append(min(CAP,float(ruls[i]+extra)));rat.append(min(1.,len(a)/max(SEQ,orig)));cycles.append(float(len(a)))
    return np.asarray(xs,np.float32),np.asarray(ys,np.float32),np.asarray(rat),np.asarray(cycles)

def tab(X):
    return np.concatenate([X[:,-1],X.mean(1),X.std(1),np.mean(np.diff(X,axis=1),1),np.mean(np.diff(X[:,-6:],axis=1),1)],1)

def rmse(y,p):return float(np.sqrt(np.mean((p-y)**2)))

def nasa(y,p):
    d=p-y;return float(np.mean(np.where(d<0,np.exp(-d/13)-1,np.exp(d/10)-1)))

class RNN(nn.Module):
    def __init__(self,kind,d,h=32):
        super().__init__();R=nn.LSTM if kind=='lstm' else nn.GRU;self.r=R(d,h,batch_first=True);self.head=nn.Sequential(nn.Linear(h,h),nn.ReLU(),nn.Linear(h,1))
    def forward(self,x):z,_=self.r(x);return self.head(z[:,-1]).squeeze(1)

def fit_rnn(kind,X,y,Xd,yd,seed,epochs=10):
    seed_all(seed);ym=float(y.mean());ys=float(y.std()+1e-6);m=RNN(kind,X.shape[2]);opt=torch.optim.AdamW(m.parameters(),lr=2e-3,weight_decay=1e-4);lossfn=nn.HuberLoss()
    dl=DataLoader(TensorDataset(torch.tensor(X),torch.tensor((y-ym)/ys)),128,shuffle=True,generator=torch.Generator().manual_seed(seed));best=(1e99,None);pat=0
    for _ in range(epochs):
        m.train()
        for xb,yb in dl:opt.zero_grad();loss=lossfn(m(xb),yb);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5);opt.step()
        m.eval()
        with torch.no_grad():p=m(torch.tensor(Xd)).numpy()*ys+ym
        v=rmse(yd,p)
        if v<best[0]-1e-5:best=(v,{k:t.detach().clone() for k,t in m.state_dict().items()});pat=0
        else:pat+=1
        if pat>=3:break
    m.load_state_dict(best[1]);return m,ym,ys

def pred_rnn(pack,X):
    m,ym,ys=pack;m.eval()
    with torch.no_grad():return np.maximum(0,m(torch.tensor(X)).numpy()*ys+ym)

def fit_pht_proxy(X,h,y,Xd,hd,seed):
    seed_all(seed);m=RNN('gru',X.shape[2],24);opt=torch.optim.AdamW(m.parameters(),lr=2e-3);dl=DataLoader(TensorDataset(torch.tensor(X),torch.tensor(h)),128,shuffle=True,generator=torch.Generator().manual_seed(seed));best=(1e99,None);pat=0
    for _ in range(8):
        m.train()
        for xb,hb in dl:opt.zero_grad();loss=nn.functional.mse_loss(torch.sigmoid(m(xb)),hb);loss.backward();opt.step()
        m.eval()
        with torch.no_grad():v=float(nn.functional.mse_loss(torch.sigmoid(m(torch.tensor(Xd))),torch.tensor(hd)))
        if v<best[0]-1e-6:best=(v,{k:t.detach().clone() for k,t in m.state_dict().items()});pat=0
        else:pat+=1
        if pat>=3:break
    m.load_state_dict(best[1]);m.eval()
    with torch.no_grad():hp=torch.sigmoid(m(torch.tensor(X))).numpy()
    r=Ridge(alpha=1.).fit(np.column_stack([hp,tab(X)]),y);return m,r

def pred_proxy(pack,X):
    m,r=pack;m.eval()
    with torch.no_grad():hp=torch.sigmoid(m(torch.tensor(X))).numpy()
    return np.maximum(0,r.predict(np.column_stack([hp,tab(X)])))

def diag(X,prefix_ratio):
    noise=np.mean(np.abs(np.diff(X,axis=1)),axis=(1,2));missing=np.mean(np.isclose(X,0.,atol=1e-7),axis=(1,2));op=np.linalg.norm(X[:,-1,:3],axis=1);return np.c_[noise,missing,prefix_ratio,op]

def threshold_mid(a,b,direction='high'):
    if direction=='high':return float((np.quantile(a,.95)+np.quantile(b,.05))/2)
    return float((np.quantile(a,.05)+np.quantile(b,.95))/2)

def fit_models(tr,te,rul,fd,seed):
    train_u,dev_u=split_units(tr,seed+int(fd[-1]));f,sc=prep(tr,train_u);trn=transform(tr,f,sc);ten=transform(te,f,sc)
    X,y,h,_=train_samples(trn,f,train_u,seed=seed);Xd,yd,hd,_=train_samples(trn,f,dev_u,stride=4,maxn=1200,seed=seed+9)
    hgb=HistGradientBoostingRegressor(max_iter=160,max_leaf_nodes=15,l2_regularization=2.,learning_rate=.05,random_state=seed).fit(tab(X),y)
    lstm=fit_rnn('lstm',X,y,Xd,yd,seed+1);gru=fit_rnn('gru',X,y,Xd,yd,seed+2);proxy=fit_pht_proxy(X,h,y,Xd,hd,seed+3)
    def preds(Z):return {'hgb':np.maximum(0,hgb.predict(tab(Z))),'lstm':pred_rnn(lstm,Z),'gru':pred_rnn(gru,Z),'pht_proxy':pred_proxy(proxy,Z)}
    dev={};
    for ci,c in enumerate(('clean','noisy','missing','short','opshift')):
        # Build corruptions from dev samples rather than test labels.
        Z=Xd.copy();pr=np.ones(len(Z))
        if c=='noisy':Z=Z+np.random.default_rng(seed+100+ci).normal(0,.15,Z.shape).astype(np.float32)
        elif c=='missing':Z[:,:,3::4]=0.
        elif c=='short':Z[:,:10]=Z[:,10:11];pr[:]=2/3
        elif c=='opshift':Z[:,:3]+=1.5
        dev[c]={'X':Z,'y':yd,'prefix':pr,'pred':preds(Z)}
    specialist={c:min(dev[c]['pred'],key=lambda k:rmse(yd,dev[c]['pred'][k])) for c in dev}
    ds={c:diag(dev[c]['X'],dev[c]['prefix']) for c in dev}
    th={'missing':threshold_mid(ds['clean'][:,1],ds['missing'][:,1]),'noise':threshold_mid(ds['clean'][:,0],ds['noisy'][:,0]),'short':threshold_mid(ds['clean'][:,2],ds['short'][:,2],direction='low'),'op':threshold_mid(ds['clean'][:,3],ds['opshift'][:,3])}
    return f,sc,preds,specialist,th,ten

def gate_predict(P,D,specialist,th):
    out=P[specialist['clean']].copy();mode=np.array(['clean']*len(out),object)
    op=D[:,3]>=th['op'];out[op]=P[specialist['opshift']][op];mode[op]='opshift'
    short=D[:,2]<=th['short'];out[short]=P[specialist['short']][short];mode[short]='short'
    noisy=D[:,0]>=th['noise'];out[noisy]=P[specialist['noisy']][noisy];mode[noisy]='noisy'
    miss=D[:,1]>=th['missing'];out[miss]=P[specialist['missing']][miss];mode[miss]='missing'
    return out,mode

def run_one(root,fd,seed):
    seed_all(seed);tr,te,rul=read_subset(root,fd);f,sc,preds,spec,th,ten=fit_models(tr,te,rul,fd,seed);rows=[]
    for ci,c in enumerate(('clean','noisy','missing','short','opshift')):
        X,y,pr,_=test_samples(ten,rul,f,c,seed+500+ci);P=preds(X);D=diag(X,pr);gp,m=gate_predict(P,D,spec,th);P['multi_axis_gate']=gp
        for name,p in P.items():rows.append({'dataset':fd,'seed':seed,'condition':c,'method':name,'rmse':rmse(y,p),'mae':float(np.mean(np.abs(p-y))),'nasa_mean':nasa(y,p)})
        oracle=np.min(np.vstack([(p-y)**2 for p in P.values() if p is not gp]),axis=0);rows.append({'dataset':fd,'seed':seed,'condition':c,'method':'oracle','rmse':float(np.sqrt(oracle.mean())),'mae':float('nan'),'nasa_mean':float('nan')})
    return rows,{'dataset':fd,'seed':seed,'specialists':spec,'thresholds':th}

def main():
    root=Path('data/cmapss_v12');download(root);allrows=[];meta=[]
    for fd in FDS:
        for seed in SEEDS:
            print(fd,seed,flush=True);r,m=run_one(root,fd,seed);allrows+=r;meta.append(m)
    df=pd.DataFrame(allrows);agg=df.groupby(['dataset','condition','method'],as_index=False).agg(rmse=('rmse','mean'),rmse_sd=('rmse','std'),mae=('mae','mean'),nasa_mean=('nasa_mean','mean'),n=('seed','count'))
    out=Path('selected_results/v12');out.mkdir(parents=True,exist_ok=True);payload={'scope':'Official C-MAPSS mirror; three training seeds per subset; PHT proxy is not faithful published PHT reproduction. Corruptions are injected stress tests.','seeds':SEEDS,'rows':allrows,'summary':agg.to_dict('records'),'metadata':meta};(out/'cmapss_multiseed.json').write_text(json.dumps(payload,indent=2,allow_nan=True));print(agg.to_string(index=False))
if __name__=='__main__':main()
