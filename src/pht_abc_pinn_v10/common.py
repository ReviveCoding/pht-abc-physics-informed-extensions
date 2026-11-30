from __future__ import annotations
from pathlib import Path
import csv, json, hashlib, math, random
import numpy as np

CONDITIONS=("id","noisy","heldout_load","heldout_noisy","future_load_shift")
REGIMES=("id","detection_range_shift","geometry_bias","joint_shift")
SEED_POOLS={
    "training":(1301,1302,1303,1304,1305),
    "development":(1401,1402,1403,1404,1405),
    "calibration":(1501,1502,1503,1504,1505),
    "confirmation":(1601,1602,1603,1604,1605,1606,1607,1608,1609,1610),
    "stress":(1701,1702,1703,1704,1705),
}

def seed_all(seed:int):
    random.seed(seed);np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed);torch.set_num_threads(1)
    except Exception: pass

def csv_write(path,rows):
    if not rows:return
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    keys=[]
    for r in rows:
        for k in r:
            if k not in keys:keys.append(k)
    with p.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction="ignore");w.writeheader();w.writerows(rows)

def dump_json(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")

def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rmse(y,p):return float(np.sqrt(np.mean((np.asarray(p)-np.asarray(y))**2)))
def mae(y,p):return float(np.mean(np.abs(np.asarray(p)-np.asarray(y))))
def nasa_score(y,p):
    d=np.asarray(p)-np.asarray(y)
    s=np.where(d<0,np.exp(-d/13.)-1.,np.exp(d/10.)-1.)
    return float(np.mean(s))
def worst_decile(y,p):
    e=np.abs(np.asarray(p)-np.asarray(y));k=max(1,int(math.ceil(.1*len(e))))
    return float(np.mean(np.partition(e,len(e)-k)[-k:]))
def upper_order(values,alpha):
    x=np.sort(np.asarray(values,float));n=len(x)
    if n==0:return math.inf
    k=min(n,max(1,int(math.ceil((n+1)*(1-alpha)))));return float(x[k-1])
def aggregate(rows,groups,metrics):
    out=[];keys=sorted({tuple(r[g] for g in groups) for r in rows},key=str)
    for key in keys:
        sub=[r for r in rows if tuple(r[g] for g in groups)==key];z={g:v for g,v in zip(groups,key)};z["n"]=len(sub)
        for m in metrics:
            vals=np.asarray([r[m] for r in sub],float);z[m]=float(vals.mean());z[m+"_sd"]=float(vals.std(ddof=1)) if len(vals)>1 else 0.
        out.append(z)
    return out
