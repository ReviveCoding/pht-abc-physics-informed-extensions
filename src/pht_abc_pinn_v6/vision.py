"""Vision v6: physics-first scene applicability and calibrated regret boundary.

The safe baseline is frozen legacy ABC.  A v5 scene-bias-aware fusion is a
fixed candidate.  Clear non-bias scenes use the candidate, clear bias scenes
fall back to ABC, and only the ambiguous band invokes a calibrated
baseline-relative regret model.  Final outer regions are calibrated after the
point pipeline is fixed.
"""
from __future__ import annotations

import csv,json
from pathlib import Path
from time import perf_counter
import numpy as np

from pht_abc_pinn.vision import localization_metrics
from pht_abc_pinn_v2.vision import containment_scores, conformal_quantile, outer_box, box_contains, encode_residual
from pht_abc_pinn_v4.vision import REGIMES,OBJECTS_PER_SCENE,_sample_scenes,_load_corrector,_boxes,_units,_combine,_scene_mse,_point_row,_aggregate
from pht_abc_pinn_v5.vision import SceneBiasModel,_select_bias_gate,_scene_mix,_select_scale,_dynamic_scale,_concat
from pht_abc_pinn_v6.boundary import CalibratedRegretModel

ALPHAS=(.20,.15,.10,.05)


def _csv(path,rows):
    if not rows:return
    with Path(path).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def _scene_features(data,abc,candidate,bias_model):
    base=SceneBiasModel._scene_features(data)
    za=encode_residual(abc,data.observations.raw,data.observations.raw).reshape(-1,OBJECTS_PER_SCENE,4)
    zc=encode_residual(candidate,data.observations.raw,data.observations.raw).reshape(-1,OBJECTS_PER_SCENE,4)
    dis=np.sqrt(np.mean((za-zc)**2,axis=2))
    spread=np.abs(data.observations.features[:,8:12]).reshape(-1,OBJECTS_PER_SCENE,4)
    depth=data.observations.features[:,16].reshape(-1,OBJECTS_PER_SCENE)
    score=bias_model.score(data)
    return np.column_stack((base,score,dis.mean(1),dis.std(1),spread.mean((1,2)),depth.mean(1),depth.std(1)))


def _repeat_scene_mask(mask):
    return np.repeat(np.asarray(mask,bool),OBJECTS_PER_SCENE)


def _select_by_scene(abc,candidate,use):
    m=_repeat_scene_mask(use)
    return np.where(m[:,None],candidate,abc)


def _fit_boundary(seed,abc_model,geom_model,bias_model,gate):
    splits=[]
    for off in (0,100):
        X=[];D=[];scores=[]
        for ri,regime in enumerate(REGIMES):
            data,_=_sample_scenes(160,130_000_000+seed*1000+off+ri,regime)
            a,g=_boxes(abc_model,data.observations),_boxes(geom_model,data.observations);s=bias_model.score(data)
            cand,_=_scene_mix(data.observations,a,g,s,gate["good_weight"],gate["bad_weight"],gate["threshold"])
            X.append(_scene_features(data,a,cand,bias_model));D.append(_scene_mse(cand,data.labels,data.observations)-_scene_mse(a,data.labels,data.observations));scores.append(s)
        splits.append((np.vstack(X),np.concatenate(D),np.concatenate(scores)))
    model=CalibratedRegretModel.fit(splits[0][0],splits[0][1],splits[1][0],splits[1][1],alpha=.1,ridge=.05)
    # Physical applicability band from independent non-bias and bias scores.
    nonbias=[];bias=[]
    for ri,regime in enumerate(REGIMES):
        data,_=_sample_scenes(160,130_500_000+seed*1000+ri,regime);s=bias_model.score(data)
        (bias if regime=="geometry_bias" else nonbias).append(s)
    nonbias=np.concatenate(nonbias);bias=np.concatenate(bias)
    low=float(np.quantile(nonbias,.90));high=float(np.quantile(bias,.10))
    if low>=high:
        mid=.5*(low+high);low=mid-.02;high=mid+.02
    return model,low,high


def _hierarchical_predict(data,abc_model,geom_model,bias_model,gate,boundary,low,high):
    a,g=_boxes(abc_model,data.observations),_boxes(geom_model,data.observations);s=bias_model.score(data)
    cand,w=_scene_mix(data.observations,a,g,s,gate["good_weight"],gate["bad_weight"],gate["threshold"])
    feat=_scene_features(data,a,cand,bias_model);upper=boundary.upper(feat)
    green=s<=low;red=s>=high;amber=~(green|red);use=green|(amber&(upper<0.))
    hier=_select_by_scene(a,cand,use)
    rule=_select_by_scene(a,cand,green)
    return {"abc":a,"candidate":cand,"rule_only":rule,"hierarchical":hier,"geometry":g,"score":s,"upper":upper,"green":green,"red":red,"amber":amber,"use":use,"geom_weight":w}


def _oracle_point(data,a,cand):
    da=_scene_mse(a,data.labels,data.observations);dc=_scene_mse(cand,data.labels,data.observations)
    use=dc<da
    return _select_by_scene(a,cand,use),use


def _calibrate_alpha(point,geom,data,bias_model,params,alpha):
    scale=_dynamic_scale(data,point,geom,bias_model,params)
    score=containment_scores(point,data.labels,scale).reshape(-1,OBJECTS_PER_SCENE).max(axis=1)
    q,_=conformal_quantile(score,alpha);return q


def _eval_outer(point,geom,data,bias_model,params,q):
    scale=_dynamic_scale(data,point,geom,bias_model,params);outer=outer_box(point,scale,q)
    contained=box_contains(outer,data.labels).reshape(-1,OBJECTS_PER_SCENE)
    from pht_abc_pinn.vision import box_parameters
    os=box_parameters(outer)[:,2:].prod(1);gs=box_parameters(data.labels)[:,2:].prod(1)
    return float(contained.all(1).mean()),float(np.mean(os/gs))


def run_experiment(output_dir,seeds):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);root=Path(__file__).resolve().parents[1]
    point_rows=[];choice_rows=[];coverage_rows=[];selection=[];start=perf_counter()
    for seed in seeds:
        abc,_=_load_corrector(root,seed,"abc");geom,_=_load_corrector(root,seed,"geometry_residual")
        dev={}
        for ri,r in enumerate(REGIMES):dev[r],_=_sample_scenes(180,131_000_000+seed*1000+ri,r)
        negative=_concat([dev["id"],dev["detection_range_shift"]],"nonbias")
        bias_model=SceneBiasModel.fit(negative,dev["geometry_bias"])
        gate,_=_select_bias_gate(dev,abc,geom,bias_model)
        boundary,low,high=_fit_boundary(seed,abc,geom,bias_model,gate)
        # Independent scale fit/eval and calibration after point pipeline is fixed.
        fit_parts=[];eval_parts=[];cal_id=None;cal_stress=[];tests={}
        for ri,r in enumerate(REGIMES):
            f,_=_sample_scenes(100,132_000_000+seed*1000+ri,r);fit_parts.append(f)
            e,_=_sample_scenes(100,133_000_000+seed*1000+ri,r);eval_parts.append(e)
            c,_=_sample_scenes(199 if r=="id" else 100,134_000_000+seed*1000+ri,r);cal_stress.append(c)
            if r=="id":cal_id=c
            tests[r],_=_sample_scenes(300,135_000_000+seed*1000+ri,r)
        def predict(data):
            p=_hierarchical_predict(data,abc,geom,bias_model,gate,boundary,low,high)
            return p["hierarchical"],p["geometry"]
        scale_sel,_=_select_scale(_concat(fit_parts,"fit"),_concat(eval_parts,"eval"),predict,bias_model);params=tuple(scale_sel["params"])
        stress=_concat(cal_stress,"stress")
        p_id,g_id=predict(cal_id);p_st,g_st=predict(stress)
        qs={"id":{a:_calibrate_alpha(p_id,g_id,cal_id,bias_model,params,a) for a in ALPHAS},"stress":{a:_calibrate_alpha(p_st,g_st,stress,bias_model,params,a) for a in ALPHAS}}
        selection.append({"data_seed":int(seed),"gate":gate,"boundary_q":boundary.q,"low_bias_threshold":low,"high_bias_threshold":high,"scale":{**scale_sel,"params":list(params)}})
        for regime,data in tests.items():
            p=_hierarchical_predict(data,abc,geom,bias_model,gate,boundary,low,high);oracle,ouse=_oracle_point(data,p["abc"],p["candidate"])
            methods={"rule_only":p["rule_only"],"learned_only":p["candidate"],"hierarchical":p["hierarchical"],"oracle":oracle,"abc":p["abc"],"geometry_residual":p["geometry"]}
            for name,pred in methods.items():
                row=_point_row(seed,regime,name,pred,data);row.update(candidate_use_rate=float(np.mean(p["use"])) if name=="hierarchical" else 0.,amber_rate=float(np.mean(p["amber"])),mean_bias_score=float(np.mean(p["score"])));point_rows.append(row)
            choice_rows.append({"data_seed":int(seed),"regime":regime,"green_rate":float(np.mean(p["green"])),"red_rate":float(np.mean(p["red"])),"amber_rate":float(np.mean(p["amber"])),"hierarchical_use_rate":float(np.mean(p["use"])),"oracle_use_rate":float(np.mean(ouse)),"regret_violation":float(np.mean((_scene_mse(p["candidate"],data.labels,data.observations)-_scene_mse(p["abc"],data.labels,data.observations))>p["upper"]+1e-12))})
            for scope in ("id","stress"):
                for alpha in ALPHAS:
                    cov,area=_eval_outer(p["hierarchical"],p["geometry"],data,bias_model,params,qs[scope][alpha])
                    coverage_rows.append({"data_seed":int(seed),"regime":regime,"calibration_scope":scope,"alpha":alpha,"target_coverage":1-alpha,"scene_coverage":cov,"outer_to_gt_area":area})
    _csv(out/"point_metrics.csv",point_rows);_csv(out/"routing_choices.csv",choice_rows);_csv(out/"coverage_pareto.csv",coverage_rows);(out/"selection.json").write_text(json.dumps(selection,indent=2,allow_nan=False))
    result={"module":"vision_v6","config":{"seeds":list(map(int,seeds)),"regimes":list(REGIMES),"alphas":list(ALPHAS)},"point_aggregate":_aggregate(point_rows,["regime","method"],["iou","normalized_mse","recall_region","precision_region","f1_region","candidate_use_rate","amber_rate"]),"coverage_aggregate":_aggregate(coverage_rows,["regime","calibration_scope","alpha"],["scene_coverage","outer_to_gt_area"]),"choices":choice_rows,"selection":selection,"elapsed_seconds":perf_counter()-start,"limitations":["Synthetic matched-object proxy with a declared geometry-bias mechanism.","Boundary calibration is marginal for the declared scene populations.","Coverage under arbitrary unseen shift is not claimed."]}
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False));return result
