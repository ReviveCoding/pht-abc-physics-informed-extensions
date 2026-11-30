from __future__ import annotations
from pathlib import Path
import csv,json,random,math,hashlib
import numpy as np

SEED_POOLS={
    'training':(1801,1802,1803,1804,1805),
    'development':(1901,1902,1903,1904,1905),
    'calibration':(2001,2002,2003,2004,2005),
    'confirmation':(2101,2102,2103,2104,2105,2106,2107,2108,2109,2110),
    'stress':(2201,2202,2203,2204,2205),
}

def seed_all(seed:int):
    random.seed(seed);np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed);torch.set_num_threads(1)
    except Exception: pass

def rmse(y,p):return float(np.sqrt(np.mean((np.asarray(p)-np.asarray(y))**2)))
def mae(y,p):return float(np.mean(np.abs(np.asarray(p)-np.asarray(y))))
def paired_ci(x,z=1.96):
    a=np.asarray(x,float)
    if len(a)<2:return [float(a.mean()),float(a.mean())]
    m=float(a.mean());h=float(z*a.std(ddof=1)/np.sqrt(len(a)));return [m-h,m+h]
def quantile_higher(x,q):
    x=np.sort(np.asarray(x,float));return float(x[min(len(x)-1,max(0,int(math.ceil(q*len(x))-1)))])
def dump_json(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')
def csv_write(path,rows):
    if not rows:return
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);keys=[]
    for r in rows:
        for k in r:
            if k not in keys:keys.append(k)
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(rows)
def aggregate(rows,groups,metrics):
    out=[]
    for key in sorted({tuple(r[g] for g in groups) for r in rows},key=str):
        sub=[r for r in rows if tuple(r[g] for g in groups)==key];z={g:v for g,v in zip(groups,key)};z['n']=len(sub)
        for m in metrics:
            a=np.asarray([r[m] for r in sub],float);z[m]=float(a.mean());z[m+'_sd']=float(a.std(ddof=1)) if len(a)>1 else 0.
        out.append(z)
    return out
def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
