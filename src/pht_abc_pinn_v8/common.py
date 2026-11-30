from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import csv, json, math, hashlib
import numpy as np
from pht_abc_pinn_v7.common import (
    CONDITIONS, RidgeModel, GroupErrorModel, PairwiseMarginModel,
    observable_group, parent_group, conformal_upper, gap_record,
)

SEED_POOLS={
    "base_training":(401,402,403,404,405),
    "selector_development":(501,502,503,504,505),
    "calibration":(601,602,603,604,605),
    "final_confirmation":(701,702,703,704,705,706,707,708,709,710),
}

def csv_write(path, rows):
    if not rows:return
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()));w.writeheader();w.writerows(rows)

def dump_json(path,obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")

def aggregate(rows,keys,metrics):
    out=[]
    groups=sorted({tuple(r[k] for k in keys) for r in rows})
    for group in groups:
        subset=[r for r in rows if tuple(r[k] for k in keys)==group]
        seeds=sorted({int(r.get("data_seed",0)) for r in subset})
        rec=dict(zip(keys,group));rec["independent_data_seeds"]=len(seeds)
        for m in metrics:
            vals=[]
            for s in seeds:
                sv=[float(r[m]) for r in subset if int(r.get("data_seed",0))==s]
                if sv:vals.append(float(np.mean(sv)))
            rec[m+"_mean"]=float(np.mean(vals)) if vals else math.nan
            rec[m+"_seed_sd"]=float(np.std(vals,ddof=1)) if len(vals)>1 else 0.
            rec[m+"_worst_seed"]=float(max(vals)) if vals else math.nan
        out.append(rec)
    return out

def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def paired_bootstrap(a,b,seed=0,n_boot=2000,cluster=None):
    a=np.asarray(a,float);b=np.asarray(b,float)
    if a.shape!=b.shape:raise ValueError("paired arrays required")
    d=a-b;rng=np.random.default_rng(seed)
    if cluster is None:
        idx=np.arange(len(d));boots=np.array([np.mean(d[rng.choice(idx,len(idx),replace=True)]) for _ in range(n_boot)])
    else:
        cluster=np.asarray(cluster);u=np.unique(cluster);boots=[]
        for _ in range(n_boot):
            chosen=rng.choice(u,len(u),replace=True);parts=[d[cluster==c] for c in chosen];boots.append(np.mean(np.concatenate(parts)))
        boots=np.asarray(boots)
    return {"mean_difference":float(np.mean(d)),"ci95":[float(np.quantile(boots,.025)),float(np.quantile(boots,.975))]}

@dataclass
class GroupThreshold:
    values:dict
    global_value:float
    min_group:int=35
    def get(self,g):
        key=str(g)
        if key in self.values:return float(self.values[key])
        par=parent_group(key)
        return float(self.values.get(par,self.global_value))


def group_quantile(values,groups,q=.8,min_group=35):
    values=np.asarray(values,float);groups=np.asarray(groups)
    d={}
    for g in sorted(set(groups.tolist())):
        ids=groups==g
        if ids.sum()>=min_group:d[str(g)]=float(np.quantile(values[ids],q,method="higher"))
    return GroupThreshold(d,float(np.quantile(values,q,method="higher")),min_group)


def decision_gap(baseline,selected,oracle,compute_baseline=0.,compute_selected=0.):
    return gap_record(baseline,selected,oracle,compute_baseline,compute_selected)
