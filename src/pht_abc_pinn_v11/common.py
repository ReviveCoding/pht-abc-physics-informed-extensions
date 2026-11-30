from __future__ import annotations
from pathlib import Path
import csv, json, hashlib, random, math
import numpy as np

CONDITIONS=("id","noisy","heldout_load","heldout_noisy","future_load_shift")
REGIMES=("id","detection_range_shift","geometry_bias","joint_shift")
SEED_POOLS={
    "training":(1801,1802,1803,1804,1805),
    "development":(1901,1902,1903,1904,1905),
    "calibration":(2001,2002,2003,2004,2005),
    "confirmation":(2101,2102,2103,2104,2105,2106,2107,2108,2109,2110),
    "stress":(2201,2202,2203,2204,2205),
}
def seed_all(seed):
    random.seed(int(seed)); np.random.seed(int(seed))
    try:
        import torch
        torch.manual_seed(int(seed)); torch.set_num_threads(1)
    except Exception: pass
def dump_json(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")
def csv_write(path,rows):
    if not rows:return
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    keys=[]
    for r in rows:
        for k in r:
            if k not in keys:keys.append(k)
    with p.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction="ignore");w.writeheader();w.writerows(rows)
def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rmse(y,p):
    y=np.asarray(y,float);p=np.asarray(p,float);return float(np.sqrt(np.mean((p-y)**2)))
def mae(y,p):
    y=np.asarray(y,float);p=np.asarray(p,float);return float(np.mean(np.abs(p-y)))
def aggregate(rows,groups,metrics):
    out=[];keys=sorted({tuple(r[g] for g in groups) for r in rows},key=str)
    for key in keys:
        sub=[r for r in rows if tuple(r[g] for g in groups)==key];z={g:v for g,v in zip(groups,key)};z["n"]=len(sub)
        for m in metrics:
            vals=np.asarray([r[m] for r in sub],float);z[m]=float(vals.mean());z[m+"_sd"]=float(vals.std(ddof=1)) if len(vals)>1 else 0.
        out.append(z)
    return out
def paired_ci(d,alpha=.05):
    x=np.asarray(d,float);n=len(x);m=float(x.mean());s=float(x.std(ddof=1)) if n>1 else 0.
    try:
        from scipy.stats import t
        q=float(t.ppf(1-alpha/2,n-1)) if n>1 else 0.
    except Exception:q=1.96
    h=q*s/max(1,np.sqrt(n));return [m-h,m+h]
def upper_order(values,alpha):
    x=np.sort(np.asarray(values,float));n=len(x)
    if n==0:return math.inf
    k=min(n,max(1,int(math.ceil((n+1)*(1-alpha)))));return float(x[k-1])
