"""v9 vision: bias-conditional point switch and efficient asymmetric outer calibration."""
from __future__ import annotations
from pathlib import Path
from time import perf_counter
import numpy as np
from pht_abc_pinn.vision import box_parameters, localization_metrics
from pht_abc_pinn_v2.vision import containment_scores,outer_box,box_contains
from pht_abc_pinn_v4.vision import REGIMES,OBJECTS_PER_SCENE,_sample_scenes,_scene_mse,_point_row,_aggregate,_units
from pht_abc_pinn_v8.vision import (_ensemble_models,_ensemble_boxes,_sequence_cues,_correct_geometry,_mix,_depth_scene,_trunc_scene,_nms_loss)
from pht_abc_pinn_v9.common import SEED_POOLS,csv_write,dump_json,aggregate,decision_gap,group_quantile

ALPHAS=(.20,.15,.10,.05)

def _combine(ds,regime):
    from pht_abc_pinn.vision import Observations,Dataset
    names=["raw","inflated","geometry","features","classes","scores"]
    obs=Observations(*(np.concatenate([getattr(d.observations,n) for d in ds]) for n in names))
    return Dataset(obs,np.concatenate([d.labels for d in ds]),regime)

def _global_point(obs,a,g,w):return _mix(obs,a,g,np.full((len(a)//OBJECTS_PER_SCENE,4),w))

def _switch(obs,global_p,corr,cue,tlo,thi,mid):
    b=np.abs(cue[:,0]);w=np.where(b<=tlo,0.,np.where(b>=thi,1.,mid))
    # interpolate in residual coordinate using existing helper
    return _mix(obs,global_p,corr,np.repeat(w[:,None],4,axis=1)),w

def _scene_bias_metrics(point,data):
    return float(np.mean(_scene_mse(point,data.labels,data.observations))),float(localization_metrics(point,data.labels)["mean_iou"]),float(np.mean(_nms_loss(point,data)))

def _scale_variant(data,point,geom,cue,variant):
    units=_units(data.observations);cand=np.maximum(np.abs(data.observations.features[:,8:12])*units,.02*units)
    var=np.repeat(np.sqrt(np.maximum(cue[:,1],1e-8)),OBJECTS_PER_SCENE)[:,None]
    res=np.repeat(cue[:,2:6].mean(1),OBJECTS_PER_SCENE)[:,None]
    trunc=np.abs(data.observations.features[:,12:16]);depth=data.observations.features[:,16]
    dmed=np.median(depth);depth_unc=(np.abs(depth-dmed)/(np.std(depth)+1e-6))[:,None]
    if variant=="candidate":return cand
    if variant=="v8":return np.maximum.reduce((cand,.35*np.abs(geom-point),.16*var*units,.08*res*units,.04*trunc*units))
    return np.maximum.reduce((cand,.22*np.abs(geom-point),.14*var*units,.06*res*units,.035*trunc*units,.025*depth_unc*units))

def _groups(regime,n):return np.array([regime]*n,object)

def _calibrate(point,geom,data,cue,variant,alpha):
    scale=_scale_variant(data,point,geom,cue,variant);score=containment_scores(point,data.labels,scale).reshape(-1,OBJECTS_PER_SCENE).max(1);return float(np.quantile(score,1-alpha,method="higher"))

def _eval_outer(point,geom,data,cue,variant,q):
    scale=_scale_variant(data,point,geom,cue,variant);outer=outer_box(point,scale*q,1.);contained=box_contains(outer,data.labels).reshape(-1,OBJECTS_PER_SCENE);os=box_parameters(outer)[:,2:].prod(1);gs=box_parameters(data.labels)[:,2:].prod(1)
    return float(np.mean(contained.all(1))),float(np.mean(os/gs))

def run_experiment(output_dir,seeds=None):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);start=perf_counter();root=Path(__file__).resolve().parents[1];seeds=tuple(seeds or SEED_POOLS["confirmation"]);abc_models,geom_models=_ensemble_models(root)
    # development datasets
    dev={};devcue={};cal={};calcue={}
    for ri,r in enumerate(REGIMES):
        ds=[];cs=[];ks=[];kcs=[]
        for s in SEED_POOLS["development"]:
            d,_=_sample_scenes(100,92_000_000+s*100+ri,r);ds.append(d);cs.append(_sequence_cues(100,92_500_000+s*100+ri,r))
        for s in SEED_POOLS["calibration"]:
            d,_=_sample_scenes(120,93_000_000+s*100+ri,r);ks.append(d);kcs.append(_sequence_cues(120,93_500_000+s*100+ri,r))
        dev[r]=_combine(ds,r);devcue[r]=np.vstack(cs);cal[r]=_combine(ks,r);calcue[r]=np.vstack(kcs)
    # tune global fusion and corrected geometry gain/switch
    global_grid=[]
    for w in (0.,.25,.5,.75,1.):
        losses={}
        for r,d in dev.items():
            a=_ensemble_boxes(abc_models,d.observations);g=_ensemble_boxes(geom_models,d.observations);p=_global_point(d.observations,a,g,w);losses[r]=_scene_bias_metrics(p,d)[0]
        global_grid.append((np.mean(list(losses.values())),max(losses.values()),w,losses))
    global_sel=min(global_grid,key=lambda x:(x[1],x[0]));gw=global_sel[2]
    candidates=[]
    for gain in (.5,.75,1.0):
        for tlo in (.05,.15,.3,.5):
            for thi in (.55,.7,.85):
                if thi<=tlo:continue
                for mid in (.25,.5,.75):
                    risks={};ious={};nms={}
                    for r,d in dev.items():
                        cue=devcue[r];a=_ensemble_boxes(abc_models,d.observations);g=_ensemble_boxes(geom_models,d.observations);gp=_global_point(d.observations,a,g,gw);cg=_correct_geometry(d.observations,cue[:,0],gain);p,_=_switch(d.observations,gp,cg,cue,tlo,thi,mid);risks[r],ious[r],nms[r]=_scene_bias_metrics(p,d)
                    # protect ID/range, reward bias/joint and NMS
                    base={}
                    for r,d in dev.items():
                        a=_ensemble_boxes(abc_models,d.observations);g=_ensemble_boxes(geom_models,d.observations);gp=_global_point(d.observations,a,g,gw);base[r]=_scene_bias_metrics(gp,d)[0]
                    feasible=risks["id"]<=base["id"]+.0015 and risks["detection_range_shift"]<=base["detection_range_shift"]+.0025
                    score=np.mean(list(risks.values()))+.25*np.mean(list(nms.values()))
                    candidates.append((0 if feasible else 1,score,max(risks.values()),gain,tlo,thi,mid,risks,ious,nms))
    sel=min(candidates,key=lambda x:(x[0],x[1],x[2]));_,_,_,gain,tlo,thi,mid,dev_risk,dev_iou,dev_nms=sel
    # choose scale variant on development/calibration by 90% coverage area objective
    variants=("candidate","v8","efficient");q_by={};scale_choice={}
    for r,d in cal.items():
        cue=calcue[r];a=_ensemble_boxes(abc_models,d.observations);g=_ensemble_boxes(geom_models,d.observations);gp=_global_point(d.observations,a,g,gw);cg=_correct_geometry(d.observations,cue[:,0],gain);point,_=_switch(d.observations,gp,cg,cue,tlo,thi,mid)
        opts=[]
        for v in variants:
            q=_calibrate(point,cg,d,cue,v,.1);cov,area=_eval_outer(point,cg,d,cue,v,q);opts.append((0 if cov>=.88 else 1,area,abs(cov-.9),v,q,cov))
        pick=min(opts,key=lambda x:(x[0],x[1],x[2]));scale_choice[r]=pick[3];q_by[r]={a:_calibrate(point,cg,d,cue,pick[3],a) for a in ALPHAS}
    point_rows=[];nms_rows=[];coverage=[];decision=[];gaps=[]
    for seed in seeds:
        for ri,r in enumerate(REGIMES):
            d,_=_sample_scenes(180,94_000_000+seed*100+ri,r);cue=_sequence_cues(180,94_500_000+seed*100+ri,r);a=_ensemble_boxes(abc_models,d.observations);g=_ensemble_boxes(geom_models,d.observations);gp=_global_point(d.observations,a,g,gw);cg=_correct_geometry(d.observations,cue[:,0],gain);sw,wscene=_switch(d.observations,gp,cg,cue,tlo,thi,mid)
            methods={"abc":a,"geometry_residual":g,"global_fusion":gp,"corrected_geometry":cg,"bias_switch":sw}
            losses=np.column_stack([_scene_mse(p,d.labels,d.observations) for p in methods.values()]);oi=np.argmin(losses,axis=1);oracle=np.empty_like(a);vals=list(methods.values())
            for s,j in enumerate(oi):oracle[s*OBJECTS_PER_SCENE:(s+1)*OBJECTS_PER_SCENE]=vals[j][s*OBJECTS_PER_SCENE:(s+1)*OBJECTS_PER_SCENE]
            methods["oracle_all"]=oracle
            for nm,p in methods.items():point_rows.append(_point_row(seed,r,nm,p,d));nms_rows.append({"data_seed":seed,"regime":r,"method":nm,"scene_loss":float(np.mean(_nms_loss(p,d)))})
            for alpha in ALPHAS:
                cov,area=_eval_outer(sw,cg,d,cue,scale_choice[r],q_by[r][alpha]);coverage.append({"data_seed":seed,"regime":r,"scope":"matched","scale_variant":scale_choice[r],"alpha":alpha,"target":1-alpha,"scene_coverage":cov,"outer_to_gt_area":area})
            gaps.append({"data_seed":seed,"regime":r,**decision_gap(_scene_mse(gp,d.labels,d.observations),_scene_mse(sw,d.labels,d.observations),np.min(losses,axis=1))})
            for s in range(180):decision.append({"module":"vision","data_seed":seed,"regime":r,"scene":s,"bias_estimate":float(cue[s,0]),"switch_weight":float(wscene[s]),"global_loss":float(losses[s,2]),"switch_loss":float(losses[s,4]),"oracle_method":list(methods.keys())[int(oi[s])]})
    csv_write(out/'point_metrics.csv',point_rows);csv_write(out/'nms_metrics.csv',nms_rows);csv_write(out/'coverage_metrics.csv',coverage);csv_write(out/'decision_log.csv',decision);csv_write(out/'gap_audit.csv',gaps)
    selection={"global_weight":gw,"gain":gain,"threshold_low":tlo,"threshold_high":thi,"mid_weight":mid,"development_risk":dev_risk,"development_iou":dev_iou,"development_nms":dev_nms,"scale_choice":scale_choice}
    dump_json(out/'selection.json',selection)
    result={"module":"vision_v9","selection":selection,"point_aggregate":_aggregate(point_rows,["regime","method"],["iou","normalized_mse","recall_region","precision_region","f1_region"]),"nms_aggregate":aggregate(nms_rows,["regime","method"],["scene_loss"]),"coverage_aggregate":aggregate(coverage,["regime","scale_variant","alpha"],["scene_coverage","outer_to_gt_area"]),"gaps":gaps,"elapsed_seconds":perf_counter()-start,"limitations":["Synthetic matched-object sequence cues and declared camera-bias dynamics, not a real RGB detector/SLAM system.","Bias switch thresholds are tuned on declared regimes and do not guarantee unknown shifts.","Outer calibration is matched-group and does not cover arbitrary calibration/test mismatch."]}
    dump_json(out/'summary.json',result);return result
