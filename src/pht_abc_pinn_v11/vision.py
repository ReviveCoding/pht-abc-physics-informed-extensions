"""v11 experiments 3-5: NMS-aware point tuning, scene selector, and depth-aware outer regions."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
from pht_abc_pinn.vision import Observations,Dataset,box_parameters,boxes_from_parameters,pairwise_iou
from pht_abc_pinn_v4.vision import REGIMES,OBJECTS_PER_SCENE,_sample_scenes,_scene_mse,_point_row,_aggregate,_units
from pht_abc_pinn_v8.vision import _ensemble_models,_ensemble_boxes,_sequence_cues,_correct_geometry,_mix,_depth_scene,_nms_loss
from pht_abc_pinn_v10.vision import _combine,_fit_residual,_scene_select,_calibrate,_outer_metrics,_features,_adaptive_scale
from .common import SEED_POOLS,csv_write,dump_json,aggregate,rmse,seed_all

def _param_mix(a,b,w):
    pa=box_parameters(a);pb=box_parameters(b);return boxes_from_parameters((1-w)*pa+w*pb)
def _scene_features(data,residual,physics,cue):
    n=len(cue);out=[]
    rp=box_parameters(data.observations.raw);rr=box_parameters(residual);pp=box_parameters(physics)
    depths=_depth_scene(data)
    for s in range(n):
        sl=slice(s*OBJECTS_PER_SCENE,(s+1)*OBJECTS_PER_SCENE);r=residual[sl];p=physics[sl];raw=data.observations.raw[sl]
        def overlap(b):
            m=pairwise_iou(b,b);v=m[np.triu_indices(len(b),1)];return (float(v.mean()) if len(v) else 0.,float(v.max()) if len(v) else 0.)
        ro=overlap(r);po=overlap(p);dis=float(np.mean((rr[sl]-pp[sl])**2));spread=float(np.mean(np.abs(data.observations.features[sl,8:12])))
        out.append([cue[s,0],cue[s,1],abs(cue[s,0]),depths[s].mean(),depths[s].std(),depths[s].max(),ro[0],ro[1],po[0],po[1],dis,spread,float(data.observations.scores[sl].mean()),float(np.mean(rp[sl,2]*rp[sl,3]))])
    return np.asarray(out,float)
def _object_scale_features(data,point,corr,cue):
    n=len(cue);rep=np.repeat(cue,OBJECTS_PER_SCENE,axis=0);p=box_parameters(point);r=box_parameters(data.observations.raw)
    return np.column_stack((_features(data),p,r,p-r,rep))
class ScaleModel:
    def __init__(self,models):self.models=models
    def predict(self,X):
        z=np.column_stack([np.maximum(.05,np.expm1(m.predict(X))) for m in self.models]);return z
def _fit_scale(data,point,corr,cue):
    X=_object_scale_features(data,point,corr,cue);gt=data.labels
    target=np.column_stack((np.maximum(point[:,0]-gt[:,0],0),np.maximum(point[:,1]-gt[:,1],0),np.maximum(gt[:,2]-point[:,2],0),np.maximum(gt[:,3]-point[:,3],0)))
    models=[HistGradientBoostingRegressor(loss="quantile",quantile=.8,max_depth=3,learning_rate=.05,max_iter=90,l2_regularization=2.,random_state=301+j).fit(X,np.log1p(target[:,j])) for j in range(4)]
    return ScaleModel(models)
def _setup(root):
    abc_models,geom_models=_ensemble_models(root);train={};dev={};cal={};devcue={};calcue={}
    for ri,r in enumerate(REGIMES):
        train[r]=_combine([_sample_scenes(40,140_000_000+s*100+ri,r)[0] for s in SEED_POOLS["training"]],r)
        dev[r]=_combine([_sample_scenes(40,141_000_000+s*100+ri,r)[0] for s in SEED_POOLS["development"]],r)
        devcue[r]=np.vstack([_sequence_cues(40,141_500_000+s*100+ri,r) for s in SEED_POOLS["development"]])
        cal[r]=_combine([_sample_scenes(50,142_000_000+s*100+ri,r)[0] for s in SEED_POOLS["calibration"]],r)
        calcue[r]=np.vstack([_sequence_cues(50,142_500_000+s*100+ri,r) for s in SEED_POOLS["calibration"]])
    residual_id,_=_fit_residual(train["id"],dev["id"])
    residual_declared,_=_fit_residual(_combine(list(train.values()),"pooled"),_combine(list(dev.values()),"pooled"))
    # Tune global fusion and the same observable range/bias physics switch on development.
    glob=[]
    for w in (0.,.25,.5,.75,1.):
        vals=[]
        for r in REGIMES:
            a=_ensemble_boxes(abc_models,dev[r].observations);g=_ensemble_boxes(geom_models,dev[r].observations);p=_mix(dev[r].observations,a,g,np.full((len(a)//OBJECTS_PER_SCENE,4),w));vals.append(np.mean(_scene_mse(p,dev[r].labels,dev[r].observations)))
        glob.append((max(vals),np.mean(vals),w))
    gw=min(glob)[2];iddepth=_depth_scene(dev["id"]).mean(1);grid=[]
    for gain in (.75,1.):
      for blo in (.2,.4):
       for bhi in (.7,.85):
        for farq in (.75,.9):
         vals=[]
         for r in REGIMES:
            d=dev[r];cue=devcue[r];a=_ensemble_boxes(abc_models,d.observations);g=_ensemble_boxes(geom_models,d.observations);gp=_mix(d.observations,a,g,np.full((len(a)//OBJECTS_PER_SCENE,4),gw));cg=_correct_geometry(d.observations,cue[:,0],gain);bias=np.abs(cue[:,0]);far=_depth_scene(d).mean(1)>float(np.quantile(iddepth,farq));idx=np.where(bias>=bhi,2,np.where((bias<=blo)&far,1,0));p=_scene_select({"global":gp,"geometry":g,"corrected":cg},idx);vals.append(float(np.mean(_scene_mse(p,d.labels,d.observations))+.35*np.mean(_nms_loss(p,d))))
         grid.append((np.mean(vals),max(vals),gain,blo,bhi,farq))
    _,_,gain,blo,bhi,farq=min(grid)
    return abc_models,geom_models,train,dev,cal,devcue,calcue,residual_id,residual_declared,gw,gain,blo,bhi,farq,iddepth
def _candidates(data,cue,abc_models,geom_models,residual_id,residual_declared,gw,gain,blo,bhi,farq,iddepth):
    o=data.observations;a=_ensemble_boxes(abc_models,o);g=_ensemble_boxes(geom_models,o);globalp=_mix(o,a,g,np.full((len(a)//OBJECTS_PER_SCENE,4),gw));corr=_correct_geometry(o,cue[:,0],gain);bias=np.abs(cue[:,0]);far=_depth_scene(data).mean(1)>float(np.quantile(iddepth,farq));idx=np.where(bias>=bhi,2,np.where((bias<=blo)&far,1,0));physics=_scene_select({"global":globalp,"geometry":g,"corrected":corr},idx);return {"residual":residual_id.predict(data),"residual_declared":residual_declared.predict(data),"physics":physics,"global":globalp,"geometry":g,"abc":a,"corrected":corr},far
def run_experiment(output_dir,seeds=None):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);t0=perf_counter();seed_all(53);seeds=tuple(seeds or SEED_POOLS["confirmation"]);root=Path(__file__).resolve().parents[1]
    abc_models,geom_models,train,dev,cal,devcue,calcue,residual_id,residual_declared,gw,gain,blo,bhi,farq,iddepth=_setup(root)
    # Experiment 3: black-box NMS-aware shrinkage of residual and physics candidates.
    shrink={}
    for key in ("residual","physics"):
        best=None
        for lam in np.linspace(.5,1.,4):
            vals=[]
            for r in REGIMES:
                cand,_=_candidates(dev[r],devcue[r],abc_models,geom_models,residual_id,residual_declared,gw,gain,blo,bhi,farq,iddepth);p=_param_mix(dev[r].observations.raw,cand[key],lam)
                vals.append(float(np.mean(_nms_loss(p,dev[r]))+.15*np.mean(_scene_mse(p,dev[r].labels,dev[r].observations))))
            z=(np.mean(vals),max(vals),float(lam))
            if best is None or z<best:best=z
        shrink[key]=best[2]
    # Experiment 4: train scene selector, primary ID-only and declared pooled diagnostic.
    feat_id=[];lab_id=[];feat_all=[];lab_all=[]
    for r in REGIMES:
        cand,_=_candidates(dev[r],devcue[r],abc_models,geom_models,residual_id,residual_declared,gw,gain,blo,bhi,farq,iddepth)
        res=_param_mix(dev[r].observations.raw,cand["residual"],shrink["residual"]);phy=_param_mix(dev[r].observations.raw,cand["physics"],shrink["physics"]);X=_scene_features(dev[r],res,phy,devcue[r]);y=(_nms_loss(phy,dev[r])<_nms_loss(res,dev[r])).astype(int);feat_all.append(X);lab_all.append(y)
        if r=="id":feat_id.append(X);lab_id.append(y)
    primary=HistGradientBoostingClassifier(max_depth=3,learning_rate=.05,max_iter=160,l2_regularization=2.,random_state=61).fit(np.vstack(feat_id),np.concatenate(lab_id))
    declared=HistGradientBoostingClassifier(max_depth=3,learning_rate=.05,max_iter=160,l2_regularization=2.,random_state=62).fit(np.vstack(feat_all),np.concatenate(lab_all))
    # Tune probability thresholds on calibration, using residual as safe incumbent.
    thresholds={}
    for name,model in (("idonly",primary),("declared",declared)):
        best=None
        for th in (.35,.45,.55,.65,.75,.85):
            losses=[]
            for r in REGIMES:
                cand,_=_candidates(cal[r],calcue[r],abc_models,geom_models,residual_id,residual_declared,gw,gain,blo,bhi,farq,iddepth);res=_param_mix(cal[r].observations.raw,cand["residual"],shrink["residual"]);phy=_param_mix(cal[r].observations.raw,cand["physics"],shrink["physics"]);pr=model.predict_proba(_scene_features(cal[r],res,phy,calcue[r]))[:,1];p=_scene_select({"residual":res,"physics":phy},(pr>=th).astype(int));losses.append(float(np.mean(_nms_loss(p,cal[r]))))
            z=(np.mean(losses),max(losses),th)
            if best is None or z<best:best=z
        thresholds[name]=best[2]
    # Experiment 5: fit scale models using the safe residual point predictor, ID-only and declared pooled.
    idcand,_=_candidates(dev["id"],devcue["id"],abc_models,geom_models,residual_id,residual_declared,gw,gain,blo,bhi,farq,iddepth);idpoint=_param_mix(dev["id"].observations.raw,idcand["residual"],shrink["residual"]);scale_id=_fit_scale(dev["id"],idpoint,idcand["corrected"],devcue["id"])
    pooled_data=_combine(list(dev.values()),"pooled");pooled_cue=np.vstack([devcue[r] for r in REGIMES]);pcands=[]
    for r in REGIMES:
        c,_=_candidates(dev[r],devcue[r],abc_models,geom_models,residual_id,residual_declared,gw,gain,blo,bhi,farq,iddepth);pcands.append((_param_mix(dev[r].observations.raw,c["residual"],shrink["residual"]),c["corrected"]))
    pooled_point=np.vstack([x[0] for x in pcands]);pooled_corr=np.vstack([x[1] for x in pcands]);scale_decl=_fit_scale(pooled_data,pooled_point,pooled_corr,pooled_cue)
    # Matched calibration quantiles for each scale.
    q={}
    for r in REGIMES:
        cand,_=_candidates(cal[r],calcue[r],abc_models,geom_models,residual_id,residual_declared,gw,gain,blo,bhi,farq,iddepth);point=_param_mix(cal[r].observations.raw,cand["residual"],shrink["residual"]);fixed=np.ones_like(point)*np.mean(_units(cal[r].observations));metric=np.maximum(.05,np.mean(_units(cal[r].observations),axis=1,keepdims=True)*(0.02+.3*np.sqrt(np.maximum(np.repeat(calcue[r][:,1],OBJECTS_PER_SCENE),0))[:,None]));metric=np.repeat(metric,4,axis=1);sid=scale_id.predict(_object_scale_features(cal[r],point,cand["corrected"],calcue[r]));sdecl=scale_decl.predict(_object_scale_features(cal[r],point,cand["corrected"],calcue[r]));q[r]={name:_calibrate(point,cal[r],sc,.1) for name,sc in (("fixed",fixed),("metric",metric),("hetero_id",sid),("hetero_declared",sdecl))}
    point_rows=[];nms_rows=[];selector_rows=[];coverage=[];decisions=[]
    for seed in seeds:
      for ri,r in enumerate(REGIMES):
        d,_=_sample_scenes(80,143_000_000+seed*100+ri,r);cue=_sequence_cues(80,143_500_000+seed*100+ri,r);cand,far=_candidates(d,cue,abc_models,geom_models,residual_id,residual_declared,gw,gain,blo,bhi,farq,iddepth)
        res=_param_mix(d.observations.raw,cand["residual"],shrink["residual"]);phy=_param_mix(d.observations.raw,cand["physics"],shrink["physics"])
        methods={"residual_gbr":cand["residual"],"physics_switch":cand["physics"],"nms_residual":res,"nms_physics":phy,"global":cand["global"],"geometry":cand["geometry"]}
        Xs=_scene_features(d,res,phy,cue);selector_probs={}
        for nm,model in (("selector_idonly",primary),("selector_declared",declared)):
            pr=model.predict_proba(Xs)[:,1];selector_probs[nm]=pr;idx=(pr>=thresholds[nm.split("_")[1]]).astype(int);methods[nm]=_scene_select({"residual":res,"physics":phy},idx)
        lres=_nms_loss(res,d);lphy=_nms_loss(phy,d);methods["nms_oracle"]=_scene_select({"residual":res,"physics":phy},(lphy<lres).astype(int))
        for nm,p in methods.items():
            point_rows.append(_point_row(seed,r,nm,p,d));nms_rows.append({"data_seed":seed,"regime":r,"method":nm,"scene_loss":float(np.mean(_nms_loss(p,d)))})
        sel=methods["selector_declared"]
        fixed=np.ones_like(sel)*np.mean(_units(d.observations));metric=np.maximum(.05,np.mean(_units(d.observations),axis=1,keepdims=True)*(0.02+.3*np.sqrt(np.maximum(np.repeat(cue[:,1],OBJECTS_PER_SCENE),0))[:,None]));metric=np.repeat(metric,4,axis=1);sid=scale_id.predict(_object_scale_features(d,sel,cand["corrected"],cue));sdecl=scale_decl.predict(_object_scale_features(d,sel,cand["corrected"],cue))
        for sn,sc in (("fixed",fixed),("metric",metric),("hetero_id",sid),("hetero_declared",sdecl)):
            cov,area=_outer_metrics(sel,d,sc,q[r][sn]);coverage.append({"data_seed":seed,"regime":r,"scale":sn,"target":.9,"scene_coverage":cov,"outer_to_gt_area":area})
        for s in range(80):decisions.append({"data_seed":seed,"regime":r,"scene":s,"residual_nms":float(lres[s]),"physics_nms":float(lphy[s]),"oracle_physics":int(lphy[s]<lres[s]),"declared_probability":float(selector_probs["selector_declared"][s])})
    csv_write(out/"point_metrics.csv",point_rows);csv_write(out/"nms_metrics.csv",nms_rows);csv_write(out/"coverage.csv",coverage);csv_write(out/"decisions.csv",decisions)
    result={"experiments":[3,4,5],"name":"vision_nms_selector_outer","point":_aggregate(point_rows,["regime","method"],["iou","normalized_mse","recall_region","precision_region","f1_region"]),"nms":aggregate(nms_rows,["regime","method"],["scene_loss"]),"coverage":aggregate(coverage,["regime","scale"],["scene_coverage","outer_to_gt_area"]),"selection":{"shrink":shrink,"selector_thresholds":thresholds,"global_weight":gw,"gain":gain,"bias_thresholds":[blo,bhi],"far_quantile":farq},"elapsed_seconds":perf_counter()-t0,"limitations":["Synthetic matched-box benchmark.","Declared selector and declared scale use declared development regimes and are diagnostic under unknown shift.","Primary safe incumbent is the ID-only residual model."]}
    dump_json(out/"summary.json",result);return result
