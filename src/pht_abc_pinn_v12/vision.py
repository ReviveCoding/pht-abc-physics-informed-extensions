"""v12 priority experiments: NMS influence-graph applicability and observable hierarchical outer calibration."""
from __future__ import annotations
from pathlib import Path
from time import perf_counter
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from pht_abc_pinn.vision import pairwise_iou,box_parameters
from pht_abc_pinn_v2.vision import outer_box,box_contains,containment_scores
from pht_abc_pinn_v2.vision import CONFIG,hard_nms
from pht_abc_pinn_v4.vision import REGIMES,OBJECTS_PER_SCENE,_sample_scenes,_scene_mse,_point_row,_aggregate,_units
from pht_abc_pinn_v8.vision import _sequence_cues,_depth_scene,_nms_loss
from pht_abc_pinn_v10.vision import _combine,_calibrate,_outer_metrics
from pht_abc_pinn_v11.vision import _setup,_candidates,_param_mix,_scene_features
from .common import SEED_POOLS,seed_all,csv_write,dump_json,aggregate,quantile_higher,paired_ci

TAU=float(CONFIG['nms_threshold'])
SHRINK={'residual':1.0,'physics':5/6}

def _graph_one(boxes,scores,classes):
    m=pairwise_iou(boxes,boxes);same=classes[:,None]==classes[None,:];iu=np.triu_indices(len(boxes),1);v=m[iu];sm=same[iu];v=v[sm]
    if len(v)==0:v=np.array([0.])
    adj=(m>=TAU)&same&(~np.eye(len(boxes),dtype=bool));deg=adj.sum(1);keep=hard_nms(boxes,scores,classes,TAU)
    near=np.mean(np.abs(v-TAU)<=.08);above=np.mean(v>=TAU)
    return np.array([v.mean(),v.max(),near,above,deg.mean(),deg.max(),len(keep),np.mean(scores[keep]) if len(keep) else 0.],float),set(map(int,keep))

def _graph_features(data,res,phy,cue):
    base=_scene_features(data,res,phy,cue);extra=[]
    for s in range(len(cue)):
        sl=slice(s*OBJECTS_PER_SCENE,(s+1)*OBJECTS_PER_SCENE);sc=data.observations.scores[sl];cl=data.observations.classes[sl]
        a,ka=_graph_one(res[sl],sc,cl);b,kb=_graph_one(phy[sl],sc,cl)
        mr=pairwise_iou(res[sl],res[sl]);mp=pairwise_iou(phy[sl],phy[sl]);same=cl[:,None]==cl[None,:];iu=np.triu_indices(OBJECTS_PER_SCENE,1);cross=np.mean(((mr[iu]>=TAU)!=(mp[iu]>=TAU))&same[iu])
        extra.append(np.r_[a,b,b-a,float(cross),len(ka.symmetric_difference(kb))])
    return np.column_stack((base,np.asarray(extra)))

def _fit_regret(X,y,seed):
    return HistGradientBoostingRegressor(loss='absolute_error',max_depth=3,learning_rate=.04,max_iter=180,l2_regularization=3.,random_state=seed).fit(X,y)

def _selector_fit(train_regs,dev,devcue,abc_models,geom_models,residual_id,residual_declared,pars,seed):
    gw,gain,blo,bhi,farq,iddepth=pars;Xs=[];ys=[]
    for r in train_regs:
        cand,_=_candidates(dev[r],devcue[r],abc_models,geom_models,residual_id,residual_declared,gw,gain,blo,bhi,farq,iddepth);res=_param_mix(dev[r].observations.raw,cand['residual'],SHRINK['residual']);phy=_param_mix(dev[r].observations.raw,cand['physics'],SHRINK['physics'])
        Xs.append(_graph_features(dev[r],res,phy,devcue[r]));ys.append(_nms_loss(phy,dev[r])-_nms_loss(res,dev[r]))
    return _fit_regret(np.vstack(Xs),np.concatenate(ys),seed)

def _tune_selector(model,cal_regs,cal,calcue,abc_models,geom_models,residual_id,residual_declared,pars):
    gw,gain,blo,bhi,farq,iddepth=pars;errs=[];records=[]
    for r in cal_regs:
        cand,_=_candidates(cal[r],calcue[r],abc_models,geom_models,residual_id,residual_declared,gw,gain,blo,bhi,farq,iddepth);res=_param_mix(cal[r].observations.raw,cand['residual'],SHRINK['residual']);phy=_param_mix(cal[r].observations.raw,cand['physics'],SHRINK['physics']);X=_graph_features(cal[r],res,phy,calcue[r]);true=_nms_loss(phy,cal[r])-_nms_loss(res,cal[r]);pred=model.predict(X);errs.extend((true-pred).tolist());records.append((r,res,phy,X,true,pred))
    best=None
    for ql in (.5,.6,.7,.8,.9):
        q=quantile_higher(errs,ql);loss=[];unsafe=[];use=[]
        for r,res,phy,X,true,pred in records:
            sel=pred+q<0;loss.append(float(np.mean(np.where(sel,_nms_loss(phy,cal[r]),_nms_loss(res,cal[r])))));unsafe.append(float(np.mean(sel&(true>0))));use.append(float(sel.mean()))
        key=(0 if np.mean(unsafe)<=.15 else 1,float(np.mean(loss)),float(np.max(loss)),float(np.mean(unsafe)),-float(np.mean(use)))
        if best is None or key<best[0]:best=(key,q,ql)
    return best[1],best[2]

def _metric_scale(data,cue):
    z=np.maximum(.05,np.mean(_units(data.observations),axis=1,keepdims=True)*(0.02+.3*np.sqrt(np.maximum(np.repeat(cue[:,1],OBJECTS_PER_SCENE),0))[:,None]))
    return np.repeat(z,4,axis=1)

def _scene_scores(point,data,scale):return containment_scores(point,data.labels,scale).reshape(-1,OBJECTS_PER_SCENE).max(1)
def _groups(data,cue,edges):
    vedges=np.asarray(edges,float);vb=np.digitize(cue[:,1],vedges);bb=(np.abs(cue[:,0])>.5).astype(int)
    return np.array([f"v{a}_b{b}" for a,b in zip(vb,bb)],object),vb,bb

def _fit_group_q(cal,calcue,point_fn,alpha=.1):
    all_var=np.concatenate([calcue[r][:,1] for r in REGIMES]);uv=np.unique(np.round(all_var,12));edges=np.array([(uv[0]+uv[1])/2,(uv[-2]+uv[-1])/2]) if len(uv)>=3 else np.quantile(all_var,[.35,.75]);scores=[];groups=[];parents=[]
    for r in REGIMES:
        p=point_fn(r);sc=_scene_scores(p,cal[r],_metric_scale(cal[r],calcue[r]));g,v,b=_groups(cal[r],calcue[r],edges);scores.extend(sc);groups.extend(g);parents.extend([f"v{x}" for x in v])
    scores=np.asarray(scores);groups=np.asarray(groups);parents=np.asarray(parents);q={'global':quantile_higher(scores,.925)}
    target={'v0_b0':.90,'v0_b1':.95,'v1_b0':.90,'v1_b1':.95,'v2_b0':.90,'v2_b1':.90}
    for parent in sorted(set(parents)):
        ids=parents==parent
        if ids.sum()>=50:q[parent]=quantile_higher(scores[ids],.925)
    for g in sorted(set(groups)):
        ids=groups==g;parent=g.split('_')[0]
        if ids.sum()>=50:
            raw=quantile_higher(scores[ids],target.get(g,.925));rho=1.0 if ids.sum()>=100 else ids.sum()/(ids.sum()+30);q[g]=rho*raw+(1-rho)*q.get(parent,q['global'])
    q['targets']=target
    return edges,q

def _outer_group_metrics(point,data,scale,cue,edges,q):
    g,_,_=_groups(data,cue,edges);mult=np.array([q.get(x,q.get(x.split('_')[0],q['global'])) for x in g]);m=np.repeat(mult,OBJECTS_PER_SCENE);out=outer_box(point,scale*m[:,None],1.);cont=box_contains(out,data.labels).reshape(-1,OBJECTS_PER_SCENE);os=box_parameters(out)[:,2:].prod(1);gs=box_parameters(data.labels)[:,2:].prod(1);return float(np.mean(cont.all(1))),float(np.mean(os/gs))

def run_experiment(output_dir,seeds=None):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);t0=perf_counter();seed_all(101);seeds=tuple(seeds or SEED_POOLS['confirmation']);root=Path(__file__).resolve().parents[1]
    abc_models,geom_models,train,dev,cal,devcue,calcue,residual_id,residual_declared,gw,gain,blo,bhi,farq,iddepth=_setup(root);pars=(gw,gain,blo,bhi,farq,iddepth)
    folds={
      'id_only':('id',),
      'leave_range':('id','geometry_bias','joint_shift'),
      'leave_bias':('id','detection_range_shift','joint_shift'),
      'leave_joint':('id','detection_range_shift','geometry_bias'),
      'declared':tuple(REGIMES),
    }
    models={};calinfo={}
    for i,(name,regs) in enumerate(folds.items()):
        m=_selector_fit(regs,dev,devcue,abc_models,geom_models,residual_id,residual_declared,pars,110+i);q,ql=_tune_selector(m,regs,cal,calcue,abc_models,geom_models,residual_id,residual_declared,pars);models[name]=m;calinfo[name]={'q':q,'level':ql}
    def cal_point(r):
        cand,_=_candidates(cal[r],calcue[r],abc_models,geom_models,residual_id,residual_declared,gw,gain,blo,bhi,farq,iddepth);return _param_mix(cal[r].observations.raw,cand['residual'],1.)
    edges,gq=_fit_group_q(cal,calcue,cal_point,.1)
    rows=[];dec=[];coverage=[]
    fold_for={'detection_range_shift':'leave_range','geometry_bias':'leave_bias','joint_shift':'leave_joint','id':'id_only'}
    for seed in seeds:
      for ri,r in enumerate(REGIMES):
        d,_=_sample_scenes(80,173_000_000+seed*100+ri,r);cue=_sequence_cues(80,173_500_000+seed*100+ri,r);cand,_=_candidates(d,cue,abc_models,geom_models,residual_id,residual_declared,gw,gain,blo,bhi,farq,iddepth);res=_param_mix(d.observations.raw,cand['residual'],1.);phy=_param_mix(d.observations.raw,cand['physics'],SHRINK['physics']);X=_graph_features(d,res,phy,cue);lr=_nms_loss(res,d);lp=_nms_loss(phy,d);oracle_sel=lp<lr
        methods={'residual':res,'physics':phy,'oracle':np.vstack([]) if False else None}
        for name in ('id_only','declared',fold_for[r]):
            pr=models[name].predict(X);sel=pr+calinfo[name]['q']<0;methods[name]=np.vstack([phy[s*OBJECTS_PER_SCENE:(s+1)*OBJECTS_PER_SCENE] if sel[s] else res[s*OBJECTS_PER_SCENE:(s+1)*OBJECTS_PER_SCENE] for s in range(len(sel))])
        methods['oracle']=np.vstack([phy[s*OBJECTS_PER_SCENE:(s+1)*OBJECTS_PER_SCENE] if oracle_sel[s] else res[s*OBJECTS_PER_SCENE:(s+1)*OBJECTS_PER_SCENE] for s in range(len(oracle_sel))])
        for name,p in methods.items():
            loss=_nms_loss(p,d);sel=(loss==lp)&(lp!=lr) if name not in ('residual','physics') else (np.ones(len(loss),bool) if name=='physics' else np.zeros(len(loss),bool));rows.append({'seed':seed,'regime':r,'method':name,'scene_loss':float(np.mean(loss)),'usage':float(np.mean(sel)),'selection_precision':float(np.mean(oracle_sel[sel])) if sel.any() else 1.})
        # observable hierarchical calibration on the safe residual point
        scale=_metric_scale(d,cue);cov,area=_outer_group_metrics(res,d,scale,cue,edges,gq);coverage.append({'seed':seed,'regime':r,'method':'observable_group_metric','coverage':cov,'area':area})
        # global metric calibration for comparison
        qglob=gq['global'];cov2,area2=_outer_metrics(res,d,scale,qglob);coverage.append({'seed':seed,'regime':r,'method':'global_metric','coverage':cov2,'area':area2})
        for s in range(len(lr)):dec.append({'seed':seed,'regime':r,'scene':s,'residual_loss':float(lr[s]),'physics_loss':float(lp[s]),'oracle_physics':int(oracle_sel[s]),'graph_crossing':float(X[s,-2])})
    agg=aggregate(rows,['regime','method'],['scene_loss','usage','selection_precision']);cagg=aggregate(coverage,['regime','method'],['coverage','area'])
    # Oracle gap recovery for held-out fold models.
    recovery=[]
    for r in REGIMES:
        a={x['method']:x['scene_loss'] for x in agg if x['regime']==r};m=fold_for[r];den=a['residual']-a['oracle'];recovery.append({'regime':r,'method':m,'gap_recovery':float((a['residual']-a[m])/den) if den>1e-12 else 0.})
    csv_write(out/'nms.csv',rows);csv_write(out/'coverage.csv',coverage);csv_write(out/'decisions.csv',dec);dump_json(out/'summary.json',{'experiment':'vision_graph_selector_and_outer','nms':agg,'coverage':cagg,'calibration':calinfo,'variance_edges':edges.tolist(),'group_q':gq,'gap_recovery':recovery,'elapsed_seconds':perf_counter()-t0,'limitations':['Synthetic fixed-density matched-box benchmark.','Leave-one-shift-family-out folds are cross-family diagnostics, not a single production router.','Outer calibration uses observable depth/bias groups but fixed scene size.']})
    return {'nms':agg,'coverage':cagg,'gap_recovery':recovery,'calibration':calinfo,'elapsed_seconds':perf_counter()-t0}
