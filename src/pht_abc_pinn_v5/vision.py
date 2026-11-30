"""Vision v5: scene-bias-aware point fusion and heteroscedastic outer scales.

This remains a synthetic matched-object box proxy.  Frozen v2 correctors are
used; the new work is a scene-level geometry reliability estimator and a
freshly calibrated directional outer region.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from pht_abc_pinn.vision import box_parameters, localization_metrics, Observations, Dataset
from pht_abc_pinn_v2.vision import containment_scores, conformal_quantile, outer_box, box_contains
from pht_abc_pinn_v4.vision import (
    REGIMES, OBJECTS_PER_SCENE, ALPHA, _sample_scenes, _load_corrector, _boxes,
    _units, _combine, _scene_mse, _point_row, _aggregate,
)


def _csv(path,rows):
    if not rows:return
    with Path(path).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def _concat(data_list,regime="mixture"):
    names=("raw","inflated","geometry","features","classes","scores")
    obs=Observations(*(np.concatenate([getattr(d.observations,n) for d in data_list]) for n in names))
    return Dataset(obs,np.concatenate([d.labels for d in data_list]),regime)


class SceneBiasModel:
    """Linear scene-level geometry-bias classifier fit on independent development scenes."""
    def __init__(self,mean,scale,coef):
        self.mean=np.asarray(mean);self.scale=np.asarray(scale);self.coef=np.asarray(coef)
    @staticmethod
    def _scene_features(data):
        x=data.observations.features[:,12:16].reshape(-1,OBJECTS_PER_SCENE,4)
        # Mean and within-scene spread distinguish a common calibration offset
        # from range-related heterogeneous changes.
        return np.column_stack((x.mean(axis=1),x.std(axis=1)))
    @classmethod
    def fit(cls,negative_data,bias_data):
        from scipy.optimize import minimize
        xn=cls._scene_features(negative_data);xp=cls._scene_features(bias_data)
        x=np.vstack((xn,xp));y=np.r_[np.zeros(len(xn)),np.ones(len(xp))]
        mean=x.mean(axis=0);scale=np.maximum(x.std(axis=0),1e-8);z=(x-mean)/scale
        design=np.column_stack((np.ones(len(z)),z))
        def obj(w):
            logits=np.clip(design@w,-40,40);p=1/(1+np.exp(-logits))
            loss=-np.mean(y*np.log(p+1e-12)+(1-y)*np.log(1-p+1e-12))+.02*np.mean(w[1:]**2)
            grad=design.T@(p-y)/len(y);grad[1:]+=.04*w[1:]/len(w[1:]);return loss,grad
        res=minimize(lambda w:obj(w),np.zeros(design.shape[1]),jac=True,method="L-BFGS-B")
        return cls(mean,scale,res.x)
    def score(self,data):
        z=(self._scene_features(data)-self.mean)/self.scale;logits=np.clip(np.column_stack((np.ones(len(z)),z))@self.coef,-40,40)
        return 1/(1+np.exp(-logits))


def _scene_mix(obs,abc,geom,score,good_weight,bad_weight,threshold):
    scene_weight=np.where(score<=threshold,good_weight,bad_weight)
    w=np.repeat(scene_weight,OBJECTS_PER_SCENE)
    point,_,_=_combine(obs,abc,geom,1.0,None)
    # _combine with 1 returns geom; combine directly in residual coordinate to preserve valid boxes.
    from pht_abc_pinn_v2.vision import encode_residual, decode_residual
    za=encode_residual(abc,obs.raw,obs.raw);zg=encode_residual(geom,obs.raw,obs.raw)
    out,_=decode_residual((1-w[:,None])*za+w[:,None]*zg,obs.raw,obs.raw)
    return out,w


def _select_bias_gate(dev,abc_model,geom_model,bias_model):
    cache={};scores=[]
    for regime,data in dev.items():
        a,g=_boxes(abc_model,data.observations),_boxes(geom_model,data.observations);s=bias_model.score(data)
        cache[regime]=(data,a,g,s);scores.append(s)
    pooled=np.concatenate(scores);thresholds=np.unique(np.r_[np.quantile(pooled,[.25,.5,.75,1.0]),np.inf])
    candidates=[]
    for threshold in thresholds:
        for good in (0.,.25,.5,.75,1.):
            for bad in (0.,.25,.5):
                risks={};ious={}
                for regime,(data,a,g,s) in cache.items():
                    p,_=_scene_mix(data.observations,a,g,s,good,bad,threshold)
                    risks[regime]=float(_scene_mse(p,data.labels,data.observations).mean())
                    ious[regime]=float(localization_metrics(p,data.labels)["mean_iou"])
                candidates.append({"threshold":float(threshold),"good_weight":good,"bad_weight":bad,"worst_risk":max(risks.values()),"mean_risk":float(np.mean(list(risks.values()))),"risks":risks,"ious":ious})
    baseline={regime:float(_scene_mse(a,data.labels,data.observations).mean()) for regime,(data,a,g,s) in cache.items()}
    feasible=[c for c in candidates if c["risks"]["id"]<=baseline["id"]+.002 and c["risks"]["geometry_bias"]<=baseline["geometry_bias"]+.002]
    selected=min(feasible or candidates,key=lambda c:(c["worst_risk"],c["mean_risk"],c["good_weight"]+c["bad_weight"]))
    selected={**selected,"noninferiority_feasible":bool(feasible),"abc_baseline_risks":baseline}
    return selected,candidates


def _base_scale(data):
    units=_units(data.observations)
    return np.maximum(np.abs(data.observations.features[:,8:12])*units,.03*units)


def _dynamic_scale(data,point,geom,bias_model,params):
    base=_base_scale(data);units=_units(data.observations)
    bias=np.repeat(bias_model.score(data),OBJECTS_PER_SCENE)[:,None]
    z=data.observations.features[:,16]
    range_score=np.abs(z-np.median(z))/(np.std(z)+1e-6)
    return np.maximum.reduce((base,params[0]*np.abs(geom-point),params[1]*bias*units,params[2]*range_score[:,None]*units))


def _calibrate(point,geom,data,bias_model,params):
    scale=_dynamic_scale(data,point,geom,bias_model,params)
    score=containment_scores(point,data.labels,scale).reshape(-1,OBJECTS_PER_SCENE).max(axis=1)
    q,_=conformal_quantile(score,ALPHA);return q


def _scale_eval(point,geom,data,bias_model,params,q):
    scale=_dynamic_scale(data,point,geom,bias_model,params);outer=outer_box(point,scale,q)
    contained=box_contains(outer,data.labels).reshape(-1,OBJECTS_PER_SCENE)
    os=box_parameters(outer)[:,2:].prod(axis=1);gs=box_parameters(data.labels)[:,2:].prod(axis=1)
    return float(np.mean(contained.all(axis=1))),float(np.mean(os/gs)),float(np.mean(scale/_units(data.observations)))


def _select_scale(fit_cal,fit_eval,predict,bias_model):
    grid=[(a,b,c) for a in (0.,.25,.5,1.) for b in (0.,.02,.05,.1) for c in (0.,.02,.05,.1)]
    rows=[]
    pcal,gcal=predict(fit_cal);peval,geval=predict(fit_eval)
    for params in grid:
        q=_calibrate(pcal,gcal,fit_cal,bias_model,params);cov,area,sratio=_scale_eval(peval,geval,fit_eval,bias_model,params,q)
        rows.append({"params":params,"q":q,"coverage":cov,"area":area,"scale_ratio":sratio})
    feasible=[r for r in rows if r["coverage"]>=.88]
    selected=min(feasible,key=lambda r:(r["area"],r["scale_ratio"])) if feasible else max(rows,key=lambda r:(r["coverage"],-r["area"]))
    return selected,rows


def run_experiment(output_dir,seeds):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);root=Path(__file__).resolve().parents[1]
    point_rows=[];coverage_rows=[];selection=[];started=perf_counter()
    for seed in seeds:
        abc,_=_load_corrector(root,seed,"abc");geom_model,_=_load_corrector(root,seed,"geometry_residual")
        # Independent splits: reference ID, gate development, scale fit/eval, final calibration and test.
        dev={};fit_parts=[];eval_parts=[];cal_id=None;cal_stress=[];tests={}
        for ri,regime in enumerate(REGIMES):
            dev[regime],_=_sample_scenes(160,91_100_000+int(seed)*1000+ri,regime)
            f,_=_sample_scenes(100,91_200_000+int(seed)*1000+ri,regime);fit_parts.append(f)
            e,_=_sample_scenes(100,91_300_000+int(seed)*1000+ri,regime);eval_parts.append(e)
            c,_=_sample_scenes(199 if regime=="id" else 100,91_400_000+int(seed)*1000+ri,regime);cal_stress.append(c)
            if regime=="id":cal_id=c
            tests[regime],_=_sample_scenes(300,91_500_000+int(seed)*1000+ri,regime)
        negative=_concat([dev["id"],dev["detection_range_shift"]],"nonbias_dev")
        bias_model=SceneBiasModel.fit(negative,dev["geometry_bias"])
        gate,grid=_select_bias_gate(dev,abc,geom_model,bias_model)
        def predict(data):
            a,g=_boxes(abc,data.observations),_boxes(geom_model,data.observations);s=bias_model.score(data)
            p,_=_scene_mix(data.observations,a,g,s,gate["good_weight"],gate["bad_weight"],gate["threshold"])
            return p,g
        scale_sel,scale_grid=_select_scale(_concat(fit_parts,"fit"),_concat(eval_parts,"eval"),predict,bias_model)
        params=tuple(scale_sel["params"])
        q_id=_calibrate(*predict(cal_id),cal_id,bias_model,params)
        stress=_concat(cal_stress,"stress");q_stress=_calibrate(*predict(stress),stress,bias_model,params)
        selection.append({"data_seed":int(seed),"gate":gate,"scale":{**scale_sel,"params":list(params)},"bias_reference":{"mean":bias_model.mean.tolist(),"scale":bias_model.scale.tolist(),"coef":bias_model.coef.tolist()},"gate_candidates":len(grid),"scale_candidates":len(scale_grid)})
        for regime,data in tests.items():
            a,g=_boxes(abc,data.observations),_boxes(geom_model,data.observations);score=bias_model.score(data)
            p,w=_scene_mix(data.observations,a,g,score,gate["good_weight"],gate["bad_weight"],gate["threshold"])
            # v4 global control selected directly on current development regimes.
            global_candidates=[]
            for weight in (0.,.25,.5,.75,1.):
                risks=[]
                for d in dev.values():
                    aa,gg=_boxes(abc,d.observations),_boxes(geom_model,d.observations);pp,_,_=_combine(d.observations,aa,gg,weight,None);risks.append(float(_scene_mse(pp,d.labels,d.observations).mean()))
                global_candidates.append((max(risks),np.mean(risks),weight))
            gw=min(global_candidates)[2];global_p,_,_=_combine(data.observations,a,g,gw,None)
            for name,pred in (("abc",a),("geometry_residual",g),("global_fusion",global_p),("scene_bias_gate",p)):
                row=_point_row(seed,regime,name,pred,data);row.update(mean_bias_score=float(score.mean()),geometry_use=float(w.mean()));point_rows.append(row)
            for scope,q in (("id",q_id),("stress",q_stress)):
                cov,area,sratio=_scale_eval(p,g,data,bias_model,params,q)
                coverage_rows.append({"data_seed":int(seed),"regime":regime,"method":"scene_bias_gate","calibration_scope":scope,"scene_coverage":cov,"outer_to_gt_area":area,"mean_scale_ratio":sratio,"q":q})
                # Candidate-only baseline with fresh calibration under the same scope.
                cal=cal_id if scope=="id" else stress
                pa,ga=predict(cal);base_params=(0.,0.,0.);qb=_calibrate(pa,ga,cal,bias_model,base_params);bcov,barea,bsratio=_scale_eval(p,g,data,bias_model,base_params,qb)
                coverage_rows.append({"data_seed":int(seed),"regime":regime,"method":"candidate_scale","calibration_scope":scope,"scene_coverage":bcov,"outer_to_gt_area":barea,"mean_scale_ratio":bsratio,"q":qb})
    _csv(out/"point_metrics.csv",point_rows);_csv(out/"coverage_metrics.csv",coverage_rows);(out/"selection.json").write_text(json.dumps(selection,indent=2,allow_nan=False))
    result={"module":"vision_v5","config":{"seeds":list(map(int,seeds)),"regimes":list(REGIMES),"alpha":ALPHA},"point_aggregate":_aggregate(point_rows,["regime","method"],["iou","normalized_mse","recall_region","precision_region","f1_region"]),"coverage_aggregate":_aggregate(coverage_rows,["regime","method","calibration_scope"],["scene_coverage","outer_to_gt_area","mean_scale_ratio"]),"selection":selection,"raw_point":point_rows,"raw_coverage":coverage_rows,"elapsed_seconds":perf_counter()-started,"limitations":["Synthetic matched-object proxy with deterministic geometry-bias mechanism.","Scene bias uses geometry-feature distribution shift and is not a universal camera-calibration detector.","Stress calibration is descriptive for the declared mixture only."]}
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False));return result
