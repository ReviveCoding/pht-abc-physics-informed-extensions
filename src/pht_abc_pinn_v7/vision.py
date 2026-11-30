"""v7 vision: learned-primary fusion with independent physical cue veto and group calibration."""
from __future__ import annotations
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.optimize import minimize

from pht_abc_pinn.vision import localization_metrics, box_parameters
from pht_abc_pinn_v2.vision import containment_scores,conformal_quantile,outer_box,box_contains,encode_residual,decode_residual
from pht_abc_pinn_v4.vision import REGIMES,OBJECTS_PER_SCENE,_sample_scenes,_load_corrector,_boxes,_scene_mse,_point_row,_aggregate,_units
from pht_abc_pinn_v7.common import csv_write,dump_json,aggregate,gap_record

ALPHAS=(.2,.15,.1,.05)


def _cue_features(data,regime,seed):
    """Synthetic observable cues independent of ABC-geometry box disagreement.

    The latent camera bias is part of the synthetic mechanism.  The returned
    measurements are noisy temporal/metric/ground-plane observations available
    to the gate, while regime labels are not used by the fitted classifier.
    """
    n=len(data.labels)//OBJECTS_PER_SCENE;rng=np.random.default_rng(seed)
    if regime in ("geometry_bias","joint_shift"):
        latent=np.abs(rng.normal(.75,.18,n))
    else:
        latent=np.abs(rng.normal(.08,.05,n))
    reproj=np.maximum(0,latent+rng.normal(0,.10,n))
    metric=np.maximum(0,.85*latent+rng.normal(0,.09,n))
    ground=np.maximum(0,1.1*latent+rng.normal(0,.12,n))
    temporal=np.maximum(0,.65*latent+rng.normal(0,.08,n))
    # Range support and candidate spread are observed but not independent bias cues.
    depth=data.observations.features[:,16].reshape(n,OBJECTS_PER_SCENE)
    spread=np.abs(data.observations.features[:,8:12]).reshape(n,OBJECTS_PER_SCENE,4)
    return np.column_stack((reproj,metric,ground,temporal,depth.mean(1),depth.std(1),spread.mean((1,2)),spread.std((1,2))))


class CueBiasModel:
    def __init__(self,mean,scale,coef):self.mean=np.asarray(mean);self.scale=np.asarray(scale);self.coef=np.asarray(coef)
    @classmethod
    def fit(cls,x,y):
        x=np.asarray(x,float);y=np.asarray(y,float);mean=x.mean(0);scale=np.maximum(x.std(0),1e-8);z=(x-mean)/scale;X=np.column_stack((np.ones(len(z)),z))
        def fg(w):
            p=1/(1+np.exp(-np.clip(X@w,-40,40)));loss=-np.mean(y*np.log(p+1e-12)+(1-y)*np.log(1-p+1e-12))+.02*np.mean(w[1:]**2)
            grad=X.T@(p-y)/len(y);grad[1:]+=.04*w[1:]/max(1,len(w)-1);return loss,grad
        res=minimize(lambda w:fg(w),np.zeros(X.shape[1]),jac=True,method="L-BFGS-B")
        return cls(mean,scale,res.x),{"success":bool(res.success),"objective":float(res.fun),"iterations":int(res.nit)}
    def score(self,x):
        z=(np.asarray(x,float)-self.mean)/self.scale;X=np.column_stack((np.ones(len(z)),z));return 1/(1+np.exp(-np.clip(X@self.coef,-40,40)))


def _mix(obs,abc,geom,scene_weight,edge_weight=None):
    za=encode_residual(abc,obs.raw,obs.raw);zg=encode_residual(geom,obs.raw,obs.raw)
    w=np.repeat(np.asarray(scene_weight,float),OBJECTS_PER_SCENE)[:,None]
    if edge_weight is not None:w=w*np.repeat(np.asarray(edge_weight,float),OBJECTS_PER_SCENE,axis=0)
    out,_=decode_residual((1-w)*za+w*zg,obs.raw,obs.raw);return out


def _select_global_weight(dev,abc_model,geom_model):
    rows=[]
    for w in (0.,.25,.5,.75,1.):
        risks={}
        for r,d in dev.items():
            a,g=_boxes(abc_model,d.observations),_boxes(geom_model,d.observations);p=_mix(d.observations,a,g,np.full(len(d.labels)//OBJECTS_PER_SCENE,w));risks[r]=float(np.mean(_scene_mse(p,d.labels,d.observations)))
        rows.append({"weight":w,"worst":max(risks.values()),"mean":float(np.mean(list(risks.values()))),"risks":risks})
    return min(rows,key=lambda x:(x["worst"],x["mean"])),rows


def _select_veto(dev,cues,abc_model,geom_model,bias_model,global_weight):
    rows=[]
    for threshold in (.3,.5,.7,.85,.95):
        for bad_weight in (0.,.1,.25,.4):
            risks={};ious={}
            for r,d in dev.items():
                a,g=_boxes(abc_model,d.observations),_boxes(geom_model,d.observations);s=bias_model.score(cues[r]);w=np.where(s>=threshold,bad_weight,global_weight);p=_mix(d.observations,a,g,w)
                risks[r]=float(np.mean(_scene_mse(p,d.labels,d.observations)));ious[r]=float(localization_metrics(p,d.labels)["mean_iou"])
            # Protect ID and geometry-bias relative to strong controls.
            abc_bias=float(np.mean(_scene_mse(_boxes(abc_model,dev["geometry_bias"].observations),dev["geometry_bias"].labels,dev["geometry_bias"].observations)))
            rows.append({"threshold":threshold,"bad_weight":bad_weight,"worst":max(risks.values()),"mean":float(np.mean(list(risks.values()))),"risks":risks,"ious":ious,"bias_excess":risks["geometry_bias"]-abc_bias})
    feasible=[r for r in rows if r["bias_excess"]<=.0015]
    return min(feasible or rows,key=lambda r:(r["worst"],r["mean"])),rows


def _edge_weights(cue,score,good_weight,bad_weight,threshold):
    n=len(score);base=np.where(score>=threshold,bad_weight,good_weight)
    # Pitch/ground residual primarily affects top/bottom; metric depth affects left/right and size.
    reproj,metric,ground,temporal=cue[:,:4].T
    lr=np.exp(-.8*(metric+reproj));tb=np.exp(-.8*(ground+temporal))
    return np.column_stack((base*lr,base*tb,base*lr,base*tb))


def _group(cue,score,depth_low,depth_high):
    depth=cue[:,4];range_ood=(depth<depth_low)|(depth>depth_high)
    out=np.full(len(score),"geo_valid",object);out[(score>=.35)&(score<.7)]="geo_uncertain";out[score>=.7]="geo_bad";out[range_ood&(score<.7)]="range_ood";out[range_ood&(score>=.7)]="joint_risk"
    return out.astype(str)


def _scale(data,point,geom,cue,score):
    units=_units(data.observations);candidate=np.maximum(np.abs(data.observations.features[:,8:12])*units,.025*units)
    c=np.repeat(cue[:,0]+cue[:,1]+cue[:,2],OBJECTS_PER_SCENE)[:,None]/3
    s=np.repeat(score,OBJECTS_PER_SCENE)[:,None]
    trunc=np.abs(data.observations.features[:,12:16])
    return np.maximum.reduce((candidate,.35*np.abs(geom-point),.12*c*units,.08*s*units,.05*trunc*units))


def _calibrate_groups(point,geom,data,cue,score,groups,alpha=.1):
    scale=_scale(data,point,geom,cue,score);sc=containment_scores(point,data.labels,scale).reshape(-1,OBJECTS_PER_SCENE).max(1);q={"global":conformal_quantile(sc,alpha)[0]}
    for g in sorted(set(groups.tolist())):
        ids=groups==g
        if ids.sum()>=35:q[g]=conformal_quantile(sc[ids],alpha)[0]
    return q


def _eval_outer(point,geom,data,cue,score,groups,q):
    scale=_scale(data,point,geom,cue,score);qq=np.array([q.get(g,q["global"]) for g in groups]);qobj=np.repeat(qq,OBJECTS_PER_SCENE)[:,None]
    outer=outer_box(point,scale*qobj,1.0)
    contained=box_contains(outer,data.labels).reshape(-1,OBJECTS_PER_SCENE);os=box_parameters(outer)[:,2:].prod(1);gs=box_parameters(data.labels)[:,2:].prod(1)
    return float(np.mean(contained.all(1))),float(np.mean(os/gs))


def run_experiment(output_dir,seeds):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);root=Path(__file__).resolve().parents[1];point_rows=[];coverage=[];choices=[];gaps=[];start=perf_counter()
    for seed in seeds:
        abc,_=_load_corrector(root,seed,"abc");geom_model,_=_load_corrector(root,seed,"geometry_residual")
        dev={};devcue={};cal={};calcue={};tests={};testcue={}
        for ri,r in enumerate(REGIMES):
            dev[r],_=_sample_scenes(220,230_000_000+seed*10000+ri,r);devcue[r]=_cue_features(dev[r],r,231_000_000+seed*10000+ri)
            cal[r],_=_sample_scenes(180,232_000_000+seed*10000+ri,r);calcue[r]=_cue_features(cal[r],r,233_000_000+seed*10000+ri)
            tests[r],_=_sample_scenes(350,234_000_000+seed*10000+ri,r);testcue[r]=_cue_features(tests[r],r,235_000_000+seed*10000+ri)
        neg=np.vstack((devcue["id"],devcue["detection_range_shift"]));pos=devcue["geometry_bias"];model,info=CueBiasModel.fit(np.vstack((neg,pos)),np.r_[np.zeros(len(neg)),np.ones(len(pos))])
        global_sel,_=_select_global_weight(dev,abc,geom_model);veto,_=_select_veto(dev,devcue,abc,geom_model,model,global_sel["weight"])
        id_depth=devcue["id"][:,4];dl,dh=float(np.quantile(id_depth,.01)),float(np.quantile(id_depth,.99))
        # Fresh group calibration, after point policy is fixed.
        q_by_regime={}
        for r,d in cal.items():
            a,g=_boxes(abc,d.observations),_boxes(geom_model,d.observations);cue=calcue[r];score=model.score(cue);ew=_edge_weights(cue,score,global_sel["weight"],veto["bad_weight"],veto["threshold"]);p=_mix(d.observations,a,g,np.ones(len(score)),ew);groups=_group(cue,score,dl,dh);q_by_regime[r]=_calibrate_groups(p,g,d,cue,score,groups,.1)
        choices.append({"data_seed":seed,"bias_model":info,"global_weight":global_sel["weight"],"veto":veto,"depth_support":[dl,dh],"calibration_q":q_by_regime})
        for r,d in tests.items():
            a,g=_boxes(abc,d.observations),_boxes(geom_model,d.observations);cue=testcue[r];score=model.score(cue)
            global_p=_mix(d.observations,a,g,np.full(len(score),global_sel["weight"]))
            ew=_edge_weights(cue,score,global_sel["weight"],veto["bad_weight"],veto["threshold"]);veto_p=_mix(d.observations,a,g,np.ones(len(score)),ew)
            # Candidate oracle across ABC, geometry, global and cue-veto.
            candidates=[a,g,global_p,veto_p];loss=np.column_stack([_scene_mse(x,d.labels,d.observations) for x in candidates]);oidx=np.argmin(loss,axis=1);oracle=np.empty_like(a)
            for si,j in enumerate(oidx):oracle[si*OBJECTS_PER_SCENE:(si+1)*OBJECTS_PER_SCENE]=candidates[j][si*OBJECTS_PER_SCENE:(si+1)*OBJECTS_PER_SCENE]
            methods={"abc":a,"geometry":g,"global_fusion":global_p,"cue_veto":veto_p,"oracle_all":oracle}
            for nm,p in methods.items():point_rows.append(_point_row(seed,r,nm,p,d))
            groups=_group(cue,score,dl,dh);q=q_by_regime[r] # matched-regime fresh calibration diagnostic
            cov,area=_eval_outer(veto_p,g,d,cue,score,groups,q);coverage.append({"data_seed":seed,"regime":r,"method":"cue_veto","scene_coverage":cov,"outer_to_gt_area":area,"target":.9})
            gaps.append({"data_seed":seed,"regime":r,**gap_record(_scene_mse(a,d.labels,d.observations),_scene_mse(veto_p,d.labels,d.observations),np.min(loss,axis=1))})
    csv_write(out/"point_metrics.csv",point_rows);csv_write(out/"coverage_metrics.csv",coverage);csv_write(out/"vision_gap_audit.csv",gaps);dump_json(out/"selection.json",choices)
    result={"module":"vision_v7","point_aggregate":_aggregate(point_rows,["regime","method"],["iou","normalized_mse","recall_region","precision_region","f1_region"]),"coverage_aggregate":aggregate(coverage,["regime","method"],["scene_coverage","outer_to_gt_area"]),"choices":choices,"gaps":gaps,"elapsed_seconds":perf_counter()-start,"limitations":["Synthetic sequence cues are generated from the declared camera-bias mechanism.","Matched objects and classes are supplied; missed detections and identity errors are not modeled.","Group calibration is diagnostic for declared regimes, not arbitrary unseen shift."]}
    dump_json(out/"summary.json",result);return result
