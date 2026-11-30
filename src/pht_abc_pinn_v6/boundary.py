"""Shared calibrated baseline-relative regret models for v6.

The learner only proposes whether a fixed candidate should replace a fixed
baseline.  A one-sided calibration residual produces an empirical upper bound
on candidate minus baseline loss.  Final physical/certificate checks remain
outside this module.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def conformal_upper(values, alpha=.1):
    x=np.sort(np.asarray(values,float))
    k=int(np.ceil((len(x)+1)*(1-alpha)))-1
    if k>=len(x): return float("inf")
    return float(x[max(0,k)])


@dataclass
class CalibratedRegretModel:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    q: float
    alpha: float

    @classmethod
    def fit(cls, x_fit, delta_fit, x_cal, delta_cal, alpha=.1, ridge=1e-2):
        x=np.asarray(x_fit,float); y=np.asarray(delta_fit,float)
        mean=x.mean(axis=0); scale=np.maximum(x.std(axis=0),1e-8)
        z=(x-mean)/scale; design=np.column_stack((np.ones(len(z)),z))
        reg=np.eye(design.shape[1]); reg[0,0]=0.
        coef=np.linalg.solve(design.T@design+ridge*reg,design.T@y)
        xc=(np.asarray(x_cal,float)-mean)/scale
        pred=np.column_stack((np.ones(len(xc)),xc))@coef
        q=conformal_upper(np.asarray(delta_cal,float)-pred,alpha)
        return cls(mean,scale,coef,q,alpha)

    def mean_delta(self,x):
        z=(np.asarray(x,float)-self.mean)/self.scale
        return np.column_stack((np.ones(len(z)),z))@self.coef

    def upper(self,x):
        return self.mean_delta(x)+self.q

    def choose_candidate(self,x,minimum_gain=0.):
        return self.upper(x)<-float(minimum_gain)


def squared_regret(candidate, baseline, truth, normalizer=None):
    c=np.asarray(candidate,float); b=np.asarray(baseline,float); y=np.asarray(truth,float)
    if normalizer is None:
        return (c-y)**2-(b-y)**2
    n=np.asarray(normalizer,float)
    return ((c-y)/n)**2-((b-y)/n)**2


def aggregate_seed_rows(rows, keys, metrics):
    out=[]
    groups=sorted({tuple(r[k] for k in keys) for r in rows})
    for group in groups:
        subset=[r for r in rows if tuple(r[k] for k in keys)==group]
        seeds=sorted({int(r["data_seed"]) for r in subset})
        rec=dict(zip(keys,group));rec["independent_data_seeds"]=len(seeds)
        for m in metrics:
            vals=[float(np.mean([r[m] for r in subset if int(r["data_seed"])==s])) for s in seeds]
            rec[m+"_mean"]=float(np.mean(vals));rec[m+"_seed_sd"]=float(np.std(vals,ddof=1)) if len(vals)>1 else 0.
        out.append(rec)
    return out
