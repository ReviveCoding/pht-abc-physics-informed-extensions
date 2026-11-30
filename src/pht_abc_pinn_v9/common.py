from __future__ import annotations
from pathlib import Path
import csv, json, hashlib, math
import numpy as np
from pht_abc_pinn_v8.common import aggregate, paired_bootstrap, decision_gap, GroupThreshold, group_quantile

CONDITIONS=("id","noisy","heldout_load","heldout_noisy","future_load_shift")
SEED_POOLS={
    "base_training":(801,802,803,804,805),
    "development":(901,902,903,904,905),
    "calibration":(1001,1002,1003,1004,1005),
    "confirmation":(1101,1102,1103,1104,1105,1106,1107,1108,1109,1110),
    "stress":(1201,1202,1203,1204,1205),
}

def csv_write(path, rows):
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

def upper_order(values,alpha):
    x=np.sort(np.asarray(values,float));n=len(x)
    if n==0:return math.inf
    k=min(n,max(1,int(math.ceil((n+1)*(1-alpha)))));return float(x[k-1])
