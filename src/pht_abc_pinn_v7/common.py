from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import csv, json, math
import numpy as np

CONDITIONS=("id","noisy","heldout_load","heldout_noisy","future_load_shift")


def csv_write(path, rows):
    if not rows: return
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def conformal_upper(values, alpha=.1):
    x=np.sort(np.asarray(values,float))
    k=int(np.ceil((len(x)+1)*(1-alpha)))-1
    if k>=len(x): return float("inf")
    return float(x[max(0,k)])


def conformal_lower_residual(pred, actual, alpha=.1):
    """q such that actual >= pred-q on calibration data marginally."""
    return conformal_upper(np.asarray(pred)-np.asarray(actual),alpha)


def observable_group(features):
    """Map PHT diagnostic rows to observable v7 groups.

    Features begin with past-support distance, future-support distance and a
    noise/residual proxy.  Thresholds are intentionally fixed and synthetic.
    """
    x=np.asarray(features,float)
    past=x[:,0]>1e-12; future=(~past)&(x[:,1]>1e-12)
    # synthetic generator uses 0.01 vs 0.03 sensor noise; residual proxy is
    # typically well-separated around 0.02.
    noisy=x[:,2]>.021
    out=np.full(len(x),"id",object)
    out[noisy]="noisy"
    out[past]="heldout_load"
    out[past&noisy]="heldout_noisy"
    out[future]="future_load_shift"
    return out.astype(str)


def parent_group(group):
    return {
        "heldout_noisy":"heldout_load",
        "noisy":"id",
        "future_load_shift":"future_load_shift",
        "heldout_load":"heldout_load",
        "id":"id",
    }.get(str(group),"global")


def _design(x, mean=None, scale=None, quadratic=True):
    x=np.asarray(x,float)
    if mean is None: mean=x.mean(0)
    if scale is None: scale=np.maximum(x.std(0),1e-8)
    z=(x-mean)/scale
    parts=[np.ones((len(z),1)),z]
    if quadratic:
        parts.append(z*z)
        # selected low-cost interactions, enough to represent support/noise
        # boundaries without making the fit unstable.
        inter=[]
        for i in range(min(6,z.shape[1])):
            for j in range(i+1,min(6,z.shape[1])):
                inter.append((z[:,i]*z[:,j])[:,None])
        if inter: parts.append(np.hstack(inter))
    return np.hstack(parts),np.asarray(mean),np.asarray(scale)


@dataclass
class RidgeModel:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    quadratic: bool=True

    @classmethod
    def fit(cls,x,y,ridge=.1,quadratic=True):
        X,mean,scale=_design(x,quadratic=quadratic);y=np.asarray(y,float)
        reg=np.eye(X.shape[1]);reg[0,0]=0
        coef=np.linalg.solve(X.T@X+ridge*reg,X.T@y)
        return cls(mean,scale,coef,quadratic)

    def predict(self,x):
        X,_,_=_design(x,self.mean,self.scale,self.quadratic)
        return X@self.coef


@dataclass
class GroupErrorModel:
    """Expert-specific absolute-error predictor with group upper calibration."""
    model: RidgeModel
    q_by_group: dict
    alpha: float

    @classmethod
    def fit(cls,x_fit,error_fit,groups_fit,x_cal,error_cal,groups_cal,alpha=.1,ridge=.1):
        # log scale stabilizes long-RUL tails; convert back after prediction.
        model=RidgeModel.fit(x_fit,np.log1p(np.asarray(error_fit,float)),ridge=ridge)
        pred=np.expm1(model.predict(x_cal));pred=np.maximum(pred,0.)
        residual=np.asarray(error_cal,float)-pred
        q={"global":conformal_upper(residual,alpha)}
        groups_cal=np.asarray(groups_cal)
        for g in sorted(set(groups_cal.tolist())):
            ids=groups_cal==g
            # At least 35 cases for a group-specific quantile, otherwise parent/global.
            if ids.sum()>=35:q[str(g)]=conformal_upper(residual[ids],alpha)
        return cls(model,q,alpha)

    def upper(self,x,groups):
        pred=np.maximum(0.,np.expm1(self.model.predict(x)))
        out=[]
        for p,g in zip(pred,np.asarray(groups)):
            key=str(g)
            if key not in self.q_by_group:
                key=parent_group(key)
            q=self.q_by_group.get(key,self.q_by_group["global"])
            out.append(max(0.,float(p+q)))
        return np.asarray(out)


@dataclass
class PairwiseMarginModel:
    """Calibrated lower bound for midpoint directional margin.

    Candidate c beats incumbent b under squared error iff
    sign(c-b)*(y-(b+c)/2)>0.
    """
    model: RidgeModel
    q_by_group: dict
    alpha: float

    @classmethod
    def fit(cls,x_fit,b_fit,c_fit,y_fit,g_fit,x_cal,b_cal,c_cal,y_cal,g_cal,alpha=.1,ridge=.1):
        def margin(b,c,y):
            return np.sign(c-b)*(y-.5*(b+c))
        mf=margin(np.asarray(b_fit),np.asarray(c_fit),np.asarray(y_fit))
        mc=margin(np.asarray(b_cal),np.asarray(c_cal),np.asarray(y_cal))
        # Include candidate/incumbent geometry directly.
        xf=np.column_stack((x_fit,b_fit,c_fit,np.abs(np.asarray(c_fit)-np.asarray(b_fit))))
        xc=np.column_stack((x_cal,b_cal,c_cal,np.abs(np.asarray(c_cal)-np.asarray(b_cal))))
        model=RidgeModel.fit(xf,mf,ridge=ridge)
        pred=model.predict(xc);resid=pred-mc
        q={"global":conformal_upper(resid,alpha)}
        g_cal=np.asarray(g_cal)
        for g in sorted(set(g_cal.tolist())):
            ids=g_cal==g
            if ids.sum()>=35:q[str(g)]=conformal_upper(resid[ids],alpha)
        return cls(model,q,alpha)

    def lower(self,x,b,c,groups):
        xx=np.column_stack((x,b,c,np.abs(np.asarray(c)-np.asarray(b))))
        pred=self.model.predict(xx);out=[]
        for p,g in zip(pred,np.asarray(groups)):
            key=str(g)
            if key not in self.q_by_group:key=parent_group(key)
            q=self.q_by_group.get(key,self.q_by_group["global"])
            out.append(float(p-q))
        return np.asarray(out)


def aggregate(rows, keys, metrics):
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


def gap_record(baseline,selected,oracle,compute_baseline=0.,compute_selected=0.):
    b=np.asarray(baseline,float);s=np.asarray(selected,float);o=np.asarray(oracle,float)
    lb=np.mean(b);ls=np.mean(s);lo=np.mean(o)
    return {
        "baseline_loss":float(lb),"selected_loss":float(ls),"oracle_loss":float(lo),
        "candidate_gap":float(lb-lo),"selection_gap":float(ls-lo),
        "gap_recovered":float((lb-ls)/(lb-lo)) if lb>lo+1e-15 else 1.,
        "compute_gap_seconds":float(compute_baseline-compute_selected),
    }


def dump_json(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")
