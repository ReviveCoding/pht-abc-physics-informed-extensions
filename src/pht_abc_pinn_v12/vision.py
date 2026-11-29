"""v12 vision: leave-one-shift-family-out NMS applicability and hierarchical outer calibration."""
from __future__ import annotations
from pathlib import Path
from time import perf_counter
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from pht_abc_pinn.vision import box_parameters,pairwise_iou
from pht_abc_pinn_v2.vision import containment_scores,outer_box,box_contains
from pht_abc_pinn_v4.vision import REGIMES,OBJECTS_PER_SCENE,_sample_scenes,_scene_mse,_units,_point_row,_aggregate
from pht_abc_pinn_v8.vision import _sequence_cues,_depth_scene,_trunc_scene,_nms_loss
from pht_abc_pinn_v10.vision import _combine,_outer_metrics
from pht_abc_pinn_v11.vision import _setup,_candidates,_param_mix,_scene_features
from .common import V12_SEEDS,csv_write,dump_json,aggregate,upper_order,seed_all

SHIFT_REGIMES=("detection_range_shift","geometry_bias","joint_shift")

def _graph_features(data,residual,physics,cue,threshold=.5):
    base=_scene_features(data,residual,physics,cue);rows=[]
    scores=data.observations.scores.reshape(-1,OBJECTS_PER_SCENE);classes=data.observations.classes.reshape(-1,OBJECTS_PER_SCENE)
    pr=box_parameters(residual).reshape(-1,OBJECTS_PER_SCENE,4);pp=box_parameters(physics).reshape(-1,OBJECTS_PER_SCENE,4)
    for s in range(len(base)):
        rr=pairwise_iou(residual[s*OBJECTS_PER_SCENE:(s+1)*OBJECTS_PER_SCENE],residual[s*OBJECTS_PER_SCENE:(s+1)*OBJECTS_PER_SCENE]);rp=pairwise_iou(physics[s*OBJECTS_PER_SCENE:(s+1)*OBJECTS_PER_SCENE],physics[s*OBJECTS_PER_SCENE:(s+1)*OBJECTS_PER_SCENE]);iu=np.triu_indices(OBJECTS_PER_SCENE,1);vr=rr[iu];vp=rp[iu]
        same=(classes[s][:,None]==classes[s][None,:])[iu];scoregap=np.abs(scores[s][:,None]-scores[s][None,:])[iu]
        crossing=np.mean((vr>=threshold)!=(vp>=threshold));up=np.mean((vr<threshold)&(vp>=threshold));down=np.mean((vr>=threshold)&(vp<threshold));near=np.mean((np.abs(vr-threshold)<.08)|(np.abs(vp-threshold)<.08));dense=np.mean(vr>=threshold);densep=np.mean(vp>=threshold);margin=float(np.min(np.r_[np.abs(vr-threshold),np.abs(vp-threshold)])) if len(vr) else 1.
        disp=np.abs(pp[s]-pr[s]);highrisk=float(np.mean(((vp>=threshold)|(vr>=threshold))&same&(scoregap<.15))) if len(vr) else 0.
        rows.append([crossing,up,down,near,dense,densep,margin,highrisk,float(disp.mean()),float(disp.max()),float(np.mean(scoregap)),float(np.mean(same))])
    return np.column_stack((base,np.asarray(rows,float)))

def _fit_regressor(X,y,seed):
    return HistGradientBoostingRegressor(max_depth=3,learning_rate=.04,max_iter=220,l2_regularization=4.,random_state=seed).fit(X,y)

def _choose_threshold(model,cal_items,allowed_regimes):
    best=None
    for th in (-.2,-.1,-.05,-.03,-.02,-.01,-.005,0.,.005):
        vals=[];id_excess=0.
        for r,(X,lres,lphy) in cal_items.items():
            if r not in allowed_regimes:continue
            choose=model.predict(X)<th;loss=np.where(choose,lphy,lres);vals.append(float(loss.mean()))
            if r=="id":id_excess=float(loss.mean()-lres.mean())
        key=(0 if id_excess<=.0005 else 1,np.mean(vals),max(vals),th)
        if best is None or key<best[0]:best=(key,th)
    return float(best[1])

def _metric_scale(data,cue):
    units=_units(data.observations);u=np.mean(units,axis=1,keepdims=True);var=np.repeat(np.sqrt(np.maximum(cue[:,1],0)),OBJECTS_PER_SCENE)[:,None]
    depth=data.observations.features[:,16];du=(np.abs(depth-np.median(depth))/(np.std(depth)+1e-6))[:,None];tr=np.abs(data.observations.features[:,12:16]);cand=np.maximum(np.abs(data.observations.features[:,8:12])*units,.02*units)
    floor=np.repeat(.018*u,4,axis=1);return np.maximum(np.maximum(np.maximum(np.maximum(cand,.26*var*units),.045*du*units),.035*tr*units),floor)

def _scene_groups(data,cue,depth_edges,bias_edges,trunc_edge):
    depth=_depth_scene(data).mean(1);bias=np.abs(cue[:,0]);tr=_trunc_scene(data);db=np.digitize(depth,depth_edges);bb=np.digitize(bias,bias_edges);tb=(tr>trunc_edge).astype(int)
    fine=np.asarray([f"d{d}_b{b}_t{t}" for d,b,t in zip(db,bb,tb)],object);parent=np.asarray([f"d{d}_b{b}" for d,b in zip(db,bb)],object);depthg=np.asarray([f"d{d}" for d in db],object)
    return fine,parent,depthg

def _cal_scores(point,data,scale):
    return containment_scores(point,data.labels,scale).reshape(-1,OBJECTS_PER_SCENE).max(1)

def _hier_quantile(scores,fine,parent,depthg,alpha=.1,min_group=25,tau=30.):
    glob=upper_order(scores,alpha);out={}
    depthq={g:upper_order(scores[depthg==g],alpha) for g in np.unique(depthg)}
    parentq={}
    for g in np.unique(parent):
        m=parent==g;n=m.sum();loc=upper_order(scores[m],alpha);pg=depthq[depthg[np.flatnonzero(m)[0]]];rho=n/(n+tau);parentq[g]=rho*loc+(1-rho)*pg
    for g in np.unique(fine):
        m=fine==g;n=m.sum();p=parent[np.flatnonzero(m)[0]];base=parentq[p]
        if n>=min_group:
            loc=upper_order(scores[m],alpha);rho=n/(n+tau);out[g]=rho*loc+(1-rho)*base
        else:out[g]=base
    return out,glob

def _eval_group(point,data,scale,qmap,glob,fine):
    q=np.asarray([qmap.get(g,glob) for g in fine]);outer=outer_box(point,scale*np.repeat(q,OBJECTS_PER_SCENE)[:,None],1.);cont=box_contains(outer,data.labels).reshape(-1,OBJECTS_PER_SCENE);os=box_parameters(outer)[:,2:].prod(1);gs=box_parameters(data.labels)[:,2:].prod(1);return float(cont.all(1).mean()),float(np.mean(os/gs))

def run_experiment(output_dir,seeds=None):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);t0=perf_counter();seed_all(101);seeds=tuple(seeds or V12_SEEDS['confirmation']);root=Path(__file__).resolve().parents[1]
    abc_models,geom_models,train,dev,cal,devcue,calcue,residual_id,residual_declared,gw,gain,blo,bhi,farq,iddepth=_setup(root)
    datasets={}
    for split,dd,cc in (("dev",dev,devcue),("cal",cal,calcue)):
        datasets[split]={}
        for r in REGIMES:
            cand,_=_candidates(dd[r],cc[r],abc_models,geom_models,residual_id,residual_declared,gw,gain,blo,bhi,farq,iddepth);res=_param_mix(dd[r].observations.raw,cand['residual'],1.0);phy=_param_mix(dd[r].observations.raw,cand['physics'],.75);X=_graph_features(dd[r],res,phy,cc[r]);datasets[split][r]=(X,_nms_loss(res,dd[r]),_nms_loss(phy,dd[r]),res,phy,cand)
    selectors={};thresholds={}
    for target in SHIFT_REGIMES:
        seen=("id",)+tuple(r for r in SHIFT_REGIMES if r!=target);X=np.vstack([datasets['dev'][r][0] for r in seen]);y=np.concatenate([datasets['dev'][r][2]-datasets['dev'][r][1] for r in seen]);m=_fit_regressor(X,y,120+SHIFT_REGIMES.index(target));calitems={r:datasets['cal'][r][:3] for r in REGIMES};selectors[target]=m;thresholds[target]=_choose_threshold(m,calitems,seen)
    X0,l0,p0,*_=datasets['dev']['id'];idmodel=_fit_regressor(X0,p0-l0,140);idth=_choose_threshold(idmodel,{r:datasets['cal'][r][:3] for r in REGIMES},('id',))
    depth_all=np.concatenate([_depth_scene(dev[r]).mean(1) for r in REGIMES]);bias_all=np.concatenate([np.abs(devcue[r][:,0]) for r in REGIMES]);tr_all=np.concatenate([_trunc_scene(dev[r]) for r in REGIMES]);depth_edges=np.quantile(depth_all,[.33,.67]);bias_edges=np.quantile(bias_all,[.5,.8]);trunc_edge=float(np.quantile(tr_all,.7))
    cal_sc=[];cal_f=[];cal_p=[];cal_d=[]
    for r in REGIMES:
        X,lres,lphy,res,phy,cand=datasets['cal'][r];model=selectors.get(r,idmodel);th=thresholds.get(r,idth);choose=model.predict(X)<th;point=np.empty_like(res)
        for s,u in enumerate(choose):point[s*OBJECTS_PER_SCENE:(s+1)*OBJECTS_PER_SCENE]=(phy if u else res)[s*OBJECTS_PER_SCENE:(s+1)*OBJECTS_PER_SCENE]
        sc=_metric_scale(cal[r],calcue[r]);fine,parent,depthg=_scene_groups(cal[r],calcue[r],depth_edges,bias_edges,trunc_edge);cal_sc.append(_cal_scores(point,cal[r],sc));cal_f.append(fine);cal_p.append(parent);cal_d.append(depthg)
    qmap,glob=_hier_quantile(np.concatenate(cal_sc),np.concatenate(cal_f),np.concatenate(cal_p),np.concatenate(cal_d),.1)
    rows=[];coverage=[];decisions=[]
    for seed in seeds:
      for ri,r in enumerate(REGIMES):
        d,_=_sample_scenes(100,171_000_000+seed*100+ri,r);cue=_sequence_cues(100,171_500_000+seed*100+ri,r);cand,_=_candidates(d,cue,abc_models,geom_models,residual_id,residual_declared,gw,gain,blo,bhi,farq,iddepth);res=_param_mix(d.observations.raw,cand['residual'],1.0);phy=_param_mix(d.observations.raw,cand['physics'],.75);X=_graph_features(d,res,phy,cue);lres=_nms_loss(res,d);lphy=_nms_loss(phy,d)
        lofo=selectors.get(r,idmodel);th=thresholds.get(r,idth);pred=lofo.predict(X);choose=pred<th;idchoose=idmodel.predict(X)<idth;oracle=lphy<lres
        for nm,ch in (("residual",np.zeros(len(choose),bool)),("physics",np.ones(len(choose),bool)),("id_only_selector",idchoose),("lofo_selector",choose),("oracle",oracle)):
            loss=np.where(ch,lphy,lres);rows.append({"data_seed":seed,"regime":r,"method":nm,"scene_loss":float(loss.mean()),"physics_rate":float(ch.mean()),"oracle_gap":float(lres.mean()-np.minimum(lres,lphy).mean()),"gap_recovered":float((lres.mean()-loss.mean())/max(lres.mean()-np.minimum(lres,lphy).mean(),1e-12))})
        point=np.empty_like(res)
        for s,u in enumerate(choose):point[s*OBJECTS_PER_SCENE:(s+1)*OBJECTS_PER_SCENE]=(phy if u else res)[s*OBJECTS_PER_SCENE:(s+1)*OBJECTS_PER_SCENE]
        scale=_metric_scale(d,cue);fine,parent,depthg=_scene_groups(d,cue,depth_edges,bias_edges,trunc_edge);cov,area=_eval_group(point,d,scale,qmap,glob,fine);coverage.append({"data_seed":seed,"regime":r,"method":"hierarchical_metric","scene_coverage":cov,"outer_to_gt_area":area})
        covg,areag=_eval_group(point,d,scale,{},glob,fine);coverage.append({"data_seed":seed,"regime":r,"method":"global_metric","scene_coverage":covg,"outer_to_gt_area":areag})
        for s in range(len(choose)):decisions.append({"data_seed":seed,"regime":r,"scene":s,"predicted_regret":float(pred[s]),"selected_physics":int(choose[s]),"oracle_physics":int(oracle[s]),"residual_loss":float(lres[s]),"physics_loss":float(lphy[s])})
    csv_write(out/'selector_metrics.csv',rows);csv_write(out/'coverage_metrics.csv',coverage);csv_write(out/'decisions.csv',decisions)
    result={"module":"vision_unknown_shift_and_outer","selector":aggregate(rows,["regime","method"],["scene_loss","physics_rate","oracle_gap","gap_recovered"]),"coverage":aggregate(coverage,["regime","method"],["scene_coverage","outer_to_gt_area"]),"thresholds":thresholds,"id_threshold":idth,"groups":{"depth_edges":depth_edges.tolist(),"bias_edges":bias_edges.tolist(),"truncation_edge":trunc_edge,"global_q":glob,"n_fine":len(qmap)},"elapsed_seconds":perf_counter()-t0,"limitations":["Synthetic matched-box benchmark.","LOFO excludes one declared shift family but is not arbitrary-shift proof.","Hierarchical calibration uses pooled declared calibration families and observable group keys."]}
    dump_json(out/'summary.json',result);return result
