"""v8 vision: sequential scene-bias correction, edge-wise fusion and grouped outer calibration."""
from __future__ import annotations
from pathlib import Path
from time import perf_counter
import numpy as np

from pht_abc_pinn.vision import box_parameters, boxes_from_parameters, localization_metrics, scene_loss
from pht_abc_pinn_v2.vision import encode_residual,decode_residual,containment_scores,conformal_quantile,outer_box,box_contains
from pht_abc_pinn_v4.vision import REGIMES,OBJECTS_PER_SCENE,_sample_scenes,_load_corrector,_boxes,_scene_mse,_point_row,_aggregate,_units
from pht_abc_pinn_v8.common import SEED_POOLS,csv_write,dump_json,aggregate,decision_gap,group_quantile

ALPHAS=(.20,.15,.10,.05)
MODEL_SEEDS=(101,202,303)


def _ensemble_models(root):
    abc=[];geom=[]
    for s in MODEL_SEEDS:
        a,_=_load_corrector(root,s,"abc");g,_=_load_corrector(root,s,"geometry_residual");abc.append(a);geom.append(g)
    return abc,geom

def _ensemble_boxes(models,obs):
    return np.mean(np.stack([_boxes(m,obs) for m in models]),axis=0)


def _sequence_cues(n_scenes,seed,regime,length=8):
    rng=np.random.default_rng(seed);target=1.0 if regime in ("geometry_bias","joint_shift") else 0.0
    # More difficult joint shift: larger process variance and noisier measurements.
    q=.025 if regime!="joint_shift" else .05
    rbase=.06 if regime not in ("detection_range_shift","joint_shift") else .10
    features=[]
    for _ in range(n_scenes):
        b=target+rng.normal(0,.08);m=[]
        for t in range(length):
            b=.86*b+.14*target+rng.normal(0,q)
            m.append([b+rng.normal(0,rbase),.9*b+rng.normal(0,rbase),1.1*b+rng.normal(0,rbase*1.2),.7*b+rng.normal(0,rbase*.9)])
        m=np.asarray(m); # scalar Kalman on normalized average
        y=np.mean(np.column_stack((m[:,0],m[:,1]/.9,m[:,2]/1.1,m[:,3]/.7)),axis=1)
        x=0.;P=.5
        for yy in y:
            P=P+q*q;K=P/(P+rbase*rbase/4);x=x+K*(yy-x);P=(1-K)*P
        resid=np.mean(np.abs(m-np.array([x,.9*x,1.1*x,.7*x])),axis=0)
        var=np.var(m,axis=0)
        features.append([x,P,*resid,*var])
    return np.asarray(features,float)


def _correct_geometry(obs,bias,gain=1.0):
    p=box_parameters(obs.geometry).copy();b=np.repeat(np.clip(gain*np.asarray(bias),0,1.5),OBJECTS_PER_SCENE)
    scale=np.column_stack((1.25**b,.80**b));orig=p[:,2:]/scale
    p[:,:2]-=orig*np.column_stack((.15*b,-.12*b));p[:,2:]=orig
    return boxes_from_parameters(p)


def _mix(obs,abc,geom,edge_weight):
    za=encode_residual(abc,obs.raw,obs.raw);zg=encode_residual(geom,obs.raw,obs.raw)
    w=np.repeat(np.asarray(edge_weight,float),OBJECTS_PER_SCENE,axis=0)
    out,_=decode_residual((1-w)*za+w*zg,obs.raw,obs.raw);return out


def _depth_scene(data):
    return data.observations.features[:,16].reshape(-1,OBJECTS_PER_SCENE)

def _trunc_scene(data):
    return np.mean(np.abs(data.observations.features[:,12:16]).reshape(-1,OBJECTS_PER_SCENE,4),axis=(1,2))


def _weights(cue,base_w,rho,var_threshold=np.inf):
    # cue: bias estimate, posterior variance, four residuals, four temporal variances
    P=cue[:,1];res=cue[:,2:6];var=cue[:,6:10]
    scene=base_w*np.exp(-rho*(P+res.mean(1)+.5*var.mean(1)))
    scene=np.where(P>var_threshold,0.,scene)
    lr=np.exp(-rho*(res[:,1]+var[:,1]));tb=np.exp(-rho*(res[:,2]+var[:,2]))
    return np.column_stack((scene*lr,scene*tb,scene*lr,scene*tb))


def _tune(dev,abc_models,geom_models,cues):
    cache={}
    for r,d in dev.items():
        a=_ensemble_boxes(abc_models,d.observations);gr=_ensemble_boxes(geom_models,d.observations);cache[r]=(d,a,gr)
    candidates=[]
    for gain in (.5,.75,1.0):
        for w in (.25,.5,.75,1.0):
            for rho in (.25,.5,1.0,1.5):
                risks={};ious={}
                for r,(d,a,gr) in cache.items():
                    cg=_correct_geometry(d.observations,cues[r][:,0],gain);ew=_weights(cues[r],w,rho);p=_mix(d.observations,a,cg,ew)
                    risks[r]=float(np.mean(_scene_mse(p,d.labels,d.observations)));ious[r]=float(localization_metrics(p,d.labels)["mean_iou"])
                abc_bias=float(np.mean(_scene_mse(cache["geometry_bias"][1],dev["geometry_bias"].labels,dev["geometry_bias"].observations)))
                feasible=risks["geometry_bias"]<=abc_bias+.0015
                candidates.append({"gain":gain,"weight":w,"rho":rho,"risks":risks,"ious":ious,"mean":float(np.mean(list(risks.values()))),"worst":max(risks.values()),"bias_excess":risks["geometry_bias"]-abc_bias,"feasible":feasible})
    feasible=[x for x in candidates if x["feasible"]]
    selected=min(feasible or candidates,key=lambda x:(x["worst"],x["mean"],x["bias_excess"]))
    # Strong global fusion control.
    global_grid=[]
    for w in (0.,.25,.5,.75,1.):
        risks={}
        for r,(d,a,gr) in cache.items():
            ew=np.full((len(d.labels)//OBJECTS_PER_SCENE,4),w);p=_mix(d.observations,a,gr,ew);risks[r]=float(np.mean(_scene_mse(p,d.labels,d.observations)))
        global_grid.append({"weight":w,"risks":risks,"mean":float(np.mean(list(risks.values()))),"worst":max(risks.values())})
    global_sel=min(global_grid,key=lambda x:(x["worst"],x["mean"]))
    return selected,global_sel,candidates


def _group(data,cue,depth_bounds):
    depth=_depth_scene(data).mean(1);dl,dh=depth_bounds;range_ood=(depth<dl)|(depth>dh);P=cue[:,1];res=cue[:,2:6].mean(1);trunc=_trunc_scene(data)
    out=np.full(len(cue),"geo_valid",object);out[(P>.015)|(res>.18)]="geo_uncertain";out[(P>.04)|(res>.32)]="geo_bad";out[range_ood&(out=="geo_valid")]="range_ood";out[range_ood&(out!="geo_valid")]="joint_risk";out[trunc>.5]="truncated"
    return out.astype(str)


def _scale(data,point,geom,cue):
    units=_units(data.observations);cand=np.maximum(np.abs(data.observations.features[:,8:12])*units,.02*units)
    var=np.repeat(np.sqrt(np.maximum(cue[:,1],1e-8)),OBJECTS_PER_SCENE)[:,None];res=np.repeat(cue[:,2:6].mean(1),OBJECTS_PER_SCENE)[:,None];tr=np.abs(data.observations.features[:,12:16])
    return np.maximum.reduce((cand,.35*np.abs(geom-point),.16*var*units,.08*res*units,.04*tr*units))


def _calibrate(point,geom,data,cue,groups,alpha):
    scale=_scale(data,point,geom,cue);score=containment_scores(point,data.labels,scale).reshape(-1,OBJECTS_PER_SCENE).max(1);q=group_quantile(score,groups,1-alpha,min_group=35);return q


def _eval_outer(point,geom,data,cue,groups,q):
    scale=_scale(data,point,geom,cue);qq=np.array([q.get(g) for g in groups]);outer=outer_box(point,scale*np.repeat(qq,OBJECTS_PER_SCENE)[:,None],1.)
    contained=box_contains(outer,data.labels).reshape(-1,OBJECTS_PER_SCENE);os=box_parameters(outer)[:,2:].prod(1);gs=box_parameters(data.labels)[:,2:].prod(1)
    return float(np.mean(contained.all(1))),float(np.mean(os/gs))


def _nms_loss(point,data):
    vals=[]
    for s in range(len(point)//OBJECTS_PER_SCENE):
        sl=slice(s*OBJECTS_PER_SCENE,(s+1)*OBJECTS_PER_SCENE)
        vals.append(scene_loss(point[sl],data.labels[sl],data.observations.scores[sl],data.observations.classes[sl]))
    return np.asarray(vals)


def run_experiment(output_dir,seeds=None):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);root=Path(__file__).resolve().parents[1];seeds=tuple(seeds or SEED_POOLS["final_confirmation"]);start=perf_counter();abc_models,geom_models=_ensemble_models(root)
    # Development and calibration are pooled over dedicated seeds.
    dev={r:[] for r in REGIMES};devcue={r:[] for r in REGIMES};cal={r:[] for r in REGIMES};calcue={r:[] for r in REGIMES}
    def combine(ds,regime):
        names=["raw","inflated","geometry","features","classes","scores"];from pht_abc_pinn.vision import Observations,Dataset
        obs=Observations(*(np.concatenate([getattr(d.observations,n) for d in ds]) for n in names));return Dataset(obs,np.concatenate([d.labels for d in ds]),regime)
    for r_i,r in enumerate(REGIMES):
        for s in SEED_POOLS["selector_development"]:
            d,_=_sample_scenes(80,40_000_000+s*100+r_i,r);dev[r].append(d);devcue[r].append(_sequence_cues(80,41_000_000+s*100+r_i,r))
        for s in SEED_POOLS["calibration"]:
            d,_=_sample_scenes(80,42_000_000+s*100+r_i,r);cal[r].append(d);calcue[r].append(_sequence_cues(80,43_000_000+s*100+r_i,r))
        dev[r]=combine(dev[r],r);devcue[r]=np.vstack(devcue[r]);cal[r]=combine(cal[r],r);calcue[r]=np.vstack(calcue[r])
    selected,global_sel,grid=_tune(dev,abc_models,geom_models,devcue)
    id_depth=_depth_scene(dev["id"]).ravel();depth_bounds=(float(np.quantile(id_depth,.01)),float(np.quantile(id_depth,.99)))
    # Calibrate matched regimes and a pooled stress fallback.
    q_regime={};q_stress={a:None for a in ALPHAS};stress_scores={a:[] for a in ALPHAS};stress_groups=[]
    for r,d in cal.items():
        a=_ensemble_boxes(abc_models,d.observations);cg=_correct_geometry(d.observations,calcue[r][:,0],selected["gain"]);ew=_weights(calcue[r],selected["weight"],selected["rho"]);p=_mix(d.observations,a,cg,ew);groups=_group(d,calcue[r],depth_bounds)
        q_regime[r]={alpha:_calibrate(p,cg,d,calcue[r],groups,alpha) for alpha in ALPHAS}
        scale=_scale(d,p,cg,calcue[r]);sc=containment_scores(p,d.labels,scale).reshape(-1,OBJECTS_PER_SCENE).max(1);stress_scores[.1].append(sc);stress_groups.append(groups)
    pooled_sc=np.concatenate(stress_scores[.1]);pooled_g=np.concatenate(stress_groups);q_stress[.1]=group_quantile(pooled_sc,pooled_g,.9,min_group=50)
    point_rows=[];coverage=[];gaps=[];decision=[];nms_rows=[]
    for seed in seeds:
        for ri,r in enumerate(REGIMES):
            d,_=_sample_scenes(150,44_000_000+seed*100+ri,r);cue=_sequence_cues(150,45_000_000+seed*100+ri,r);a=_ensemble_boxes(abc_models,d.observations);gr=_ensemble_boxes(geom_models,d.observations);cg=_correct_geometry(d.observations,cue[:,0],selected["gain"])
            global_p=_mix(d.observations,a,gr,np.full((150,4),global_sel["weight"]));ew=_weights(cue,selected["weight"],selected["rho"]);v8=_mix(d.observations,a,cg,ew)
            cand=[a,gr,cg,global_p,v8];loss=np.column_stack([_scene_mse(x,d.labels,d.observations) for x in cand]);oi=np.argmin(loss,axis=1);oracle=np.empty_like(a)
            for s,j in enumerate(oi):oracle[s*OBJECTS_PER_SCENE:(s+1)*OBJECTS_PER_SCENE]=cand[j][s*OBJECTS_PER_SCENE:(s+1)*OBJECTS_PER_SCENE]
            methods={"abc":a,"geometry_residual":gr,"corrected_geometry":cg,"global_fusion":global_p,"v8_edge_fusion":v8,"oracle_all":oracle}
            for nm,p in methods.items():point_rows.append(_point_row(seed,r,nm,p,d));nms_rows.append({"data_seed":seed,"regime":r,"method":nm,"scene_loss":float(_nms_loss(p,d).mean())})
            groups=_group(d,cue,depth_bounds)
            for alpha in ALPHAS:
                cov,area=_eval_outer(v8,cg,d,cue,groups,q_regime[r][alpha]);coverage.append({"data_seed":seed,"regime":r,"scope":"matched_group","alpha":alpha,"target":1-alpha,"scene_coverage":cov,"outer_to_gt_area":area})
            cov,area=_eval_outer(v8,cg,d,cue,groups,q_stress[.1]);coverage.append({"data_seed":seed,"regime":r,"scope":"stress_group","alpha":.1,"target":.9,"scene_coverage":cov,"outer_to_gt_area":area})
            gaps.append({"data_seed":seed,"regime":r,**decision_gap(_scene_mse(a,d.labels,d.observations),_scene_mse(v8,d.labels,d.observations),np.min(loss,axis=1))})
            trunc=_trunc_scene(d);cut=np.quantile(trunc,.75)
            for s in range(150):decision.append({"module":"vision","data_seed":seed,"regime":r,"scene":s,"bias_estimate":float(cue[s,0]),"bias_variance":float(cue[s,1]),"group":str(groups[s]),"edge_weight_mean":float(np.mean(ew[s])),"selected_loss":float(loss[s,4]),"abc_loss":float(loss[s,0]),"oracle_method":int(oi[s]),"high_truncation":int(trunc[s]>=cut)})
    csv_write(out/"point_metrics.csv",point_rows);csv_write(out/"coverage_metrics.csv",coverage);csv_write(out/"nms_metrics.csv",nms_rows);csv_write(out/"vision_gap_audit.csv",gaps);csv_write(out/"decision_log.csv",decision);dump_json(out/"selection.json",{"selected":selected,"global":global_sel,"depth_bounds":depth_bounds,"grid_size":len(grid)})
    result={"module":"vision_v8","selection":{"selected":selected,"global":global_sel},"point_aggregate":_aggregate(point_rows,["regime","method"],["iou","normalized_mse","recall_region","precision_region","f1_region"]),"coverage_aggregate":aggregate(coverage,["regime","scope","alpha"],["scene_coverage","outer_to_gt_area"]),"nms_aggregate":aggregate(nms_rows,["regime","method"],["scene_loss"]),"gaps":gaps,"elapsed_seconds":perf_counter()-start,"limitations":["Synthetic matched boxes and declared camera-bias dynamics; not an RGB detector or real SLAM calibration system.","Temporal cues are generated independently from labels but from the declared bias mechanism.","Matched group calibration does not guarantee unknown shifts; stress fallback is diagnostic."]}
    dump_json(out/"summary.json",result);return result
