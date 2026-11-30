"""v10 ABC standard box baselines and range/bias-conditional point benchmark."""
from __future__ import annotations
from pathlib import Path
from time import perf_counter
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from pht_abc_pinn.vision import Observations,Dataset,box_parameters,boxes_from_parameters
from pht_abc_pinn_v2.vision import containment_scores,outer_box,box_contains
from pht_abc_pinn_v4.vision import REGIMES,OBJECTS_PER_SCENE,_sample_scenes,_scene_mse,_point_row,_aggregate,_units
from pht_abc_pinn_v8.vision import _ensemble_models,_ensemble_boxes,_sequence_cues,_correct_geometry,_mix,_depth_scene,_nms_loss
from pht_abc_pinn_v10.common import SEED_POOLS,csv_write,dump_json,aggregate
ALPHAS=(.20,.15,.10,.05)

def _combine(ds,regime):
    names=("raw","inflated","geometry","features","classes","scores");obs=Observations(*(np.concatenate([getattr(d.observations,n) for d in ds]) for n in names));return Dataset(obs,np.concatenate([d.labels for d in ds]),regime)
def _params_mix(*boxes,weights):
    ps=[box_parameters(b) for b in boxes];w=np.asarray(weights,float);w=w/w.sum();return boxes_from_parameters(sum(a*b for a,b in zip(w,ps)))
def _expand(raw,frac):
    p=box_parameters(raw).copy();f=np.asarray(frac,float)
    if f.ndim==0:f=np.repeat(f,4)
    l,t,r,b=f;w=p[:,2].copy();h=p[:,3].copy();p[:,0]+=.5*(r-l)*w;p[:,1]+=.5*(b-t)*h;p[:,2]*=1+l+r;p[:,3]*=1+t+b;return boxes_from_parameters(p)
def _confidence_expand(data,k):
    score=np.clip(data.observations.scores,0,1);f=k*(1-score);p=box_parameters(data.observations.raw).copy();p[:,2:]*=(1+2*f[:,None]);return boxes_from_parameters(p)
def _features(data):
    o=data.observations;return np.column_stack((o.features,box_parameters(o.raw),box_parameters(o.inflated),box_parameters(o.geometry),o.scores,o.classes))
class ResidualGBR:
    def __init__(self,models):self.models=models
    def predict(self,data):
        X=_features(data);raw=box_parameters(data.observations.raw);r=np.column_stack([m.predict(X) for m in self.models]);p=raw+r;p[:,2:]=np.maximum(p[:,2:],1e-4);return boxes_from_parameters(p)
def _fit_residual(train,dev):
    X=_features(train);raw=box_parameters(train.observations.raw);y=box_parameters(train.labels)-raw;Xd=_features(dev);best=None
    for depth in (2,3,4):
        ms=[HistGradientBoostingRegressor(max_depth=depth,learning_rate=.05,max_iter=180,l2_regularization=2.,random_state=71+j).fit(X,y[:,j]) for j in range(4)];m=ResidualGBR(ms);p=m.predict(dev);loss=float(np.mean(_scene_mse(p,dev.labels,dev.observations)))
        if best is None or loss<best[0]:best=(loss,m,depth)
    return best[1],{"depth":best[2],"dev_scene_mse":best[0]}
def _scene_select(cands,index):
    out=np.empty_like(next(iter(cands.values())));names=list(cands)
    for s,j in enumerate(index):out[s*OBJECTS_PER_SCENE:(s+1)*OBJECTS_PER_SCENE]=cands[names[int(j)]][s*OBJECTS_PER_SCENE:(s+1)*OBJECTS_PER_SCENE]
    return out
def _calibrate(point,data,scale,alpha):
    sc=containment_scores(point,data.labels,scale).reshape(-1,OBJECTS_PER_SCENE).max(1);return float(np.quantile(sc,1-alpha,method="higher"))
def _outer_metrics(point,data,scale,q):
    out=outer_box(point,scale*q,1.);cont=box_contains(out,data.labels).reshape(-1,OBJECTS_PER_SCENE);os=box_parameters(out)[:,2:].prod(1);gs=box_parameters(data.labels)[:,2:].prod(1);return float(np.mean(cont.all(1))),float(np.mean(os/gs))
def _adaptive_scale(data,point,corr,cue):
    units=_units(data.observations);cand=np.maximum(np.abs(data.observations.features[:,8:12])*units,.02*units);var=np.repeat(np.sqrt(np.maximum(cue[:,1],1e-8)),OBJECTS_PER_SCENE)[:,None];depth=data.observations.features[:,16];du=(np.abs(depth-np.median(depth))/(np.std(depth)+1e-6))[:,None];tr=np.abs(data.observations.features[:,12:16]);return np.maximum.reduce((cand,.18*np.abs(corr-point),.14*var*units,.05*du*units,.04*tr*units))

def run_experiment(output_dir,seeds=None):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);t0=perf_counter();seeds=tuple(seeds or SEED_POOLS["confirmation"]);root=Path(__file__).resolve().parents[1];abc_models,geom_models=_ensemble_models(root);train={};dev={};cal={};devcue={};calcue={}
    for ri,r in enumerate(REGIMES):
        train[r]=_combine([_sample_scenes(100,120_000_000+s*100+ri,r)[0] for s in SEED_POOLS["training"]],r);dev[r]=_combine([_sample_scenes(100,121_000_000+s*100+ri,r)[0] for s in SEED_POOLS["development"]],r);devcue[r]=np.vstack([_sequence_cues(100,121_500_000+s*100+ri,r) for s in SEED_POOLS["development"]]);cal[r]=_combine([_sample_scenes(120,122_000_000+s*100+ri,r)[0] for s in SEED_POOLS["calibration"]],r);calcue[r]=np.vstack([_sequence_cues(120,122_500_000+s*100+ri,r) for s in SEED_POOLS["calibration"]])
    train_all=_combine(list(train.values()),"pooled");dev_all=_combine(list(dev.values()),"pooled");residual_id,ri_id=_fit_residual(train["id"],dev["id"]);residual_declared,ri_declared=_fit_residual(train_all,dev_all)
    def macro(method):return float(np.mean([np.mean(_scene_mse(method(r,dev[r]),dev[r].labels,dev[r].observations)) for r in REGIMES]))
    sym=min((macro(lambda r,d,f=f:_expand(d.observations.raw,f)),f) for f in (0.,.02,.04,.06,.08,.1))[1];asym_grid=[]
    for lr in (0.,.02,.04,.06):
        for tb in (0.,.02,.04,.06):asym_grid.append((macro(lambda r,d,lr=lr,tb=tb:_expand(d.observations.raw,(lr,tb,lr,tb))),lr,tb))
    _,alr,atb=min(asym_grid);conf=min((macro(lambda r,d,k=k:_confidence_expand(d,k)),k) for k in (.02,.05,.1,.15,.2))[1];glob=[]
    for w in (0.,.25,.5,.75,1.):
        vals=[]
        for r in REGIMES:
            a=_ensemble_boxes(abc_models,dev[r].observations);g=_ensemble_boxes(geom_models,dev[r].observations);p=_mix(dev[r].observations,a,g,np.full((len(a)//OBJECTS_PER_SCENE,4),w));vals.append(np.mean(_scene_mse(p,dev[r].labels,dev[r].observations)))
        glob.append((max(vals),np.mean(vals),w))
    gw=min(glob)[2];cand=[];iddepth=_depth_scene(dev["id"]).mean(1)
    for gain in (.5,.75,1.):
        for blo in (.15,.3,.5):
            for bhi in (.65,.8,.9):
                for farq in (.7,.8,.9):
                    losses=[]
                    for r in REGIMES:
                        d=dev[r];cue=devcue[r];a=_ensemble_boxes(abc_models,d.observations);g=_ensemble_boxes(geom_models,d.observations);gp=_mix(d.observations,a,g,np.full((len(a)//OBJECTS_PER_SCENE,4),gw));cg=_correct_geometry(d.observations,cue[:,0],gain);bias=np.abs(cue[:,0]);depth=_depth_scene(d).mean(1);far=depth>float(np.quantile(iddepth,farq));idx=np.where(bias>=bhi,2,np.where((bias<=blo)&far,1,0));p=_scene_select({"global":gp,"geometry":g,"corrected":cg},idx);losses.append(np.mean(_scene_mse(p,d.labels,d.observations))+.25*np.mean(_nms_loss(p,d)))
                    cand.append((np.mean(losses),max(losses),gain,blo,bhi,farq))
    _,_,gain,blo,bhi,farq=min(cand);q_ad={};q_fixed={}
    for r in REGIMES:
        d=cal[r];cue=calcue[r];a=_ensemble_boxes(abc_models,d.observations);g=_ensemble_boxes(geom_models,d.observations);gp=_mix(d.observations,a,g,np.full((len(a)//OBJECTS_PER_SCENE,4),gw));cg=_correct_geometry(d.observations,cue[:,0],gain);bias=np.abs(cue[:,0]);far=_depth_scene(d).mean(1)>float(np.quantile(iddepth,farq));idx=np.where(bias>=bhi,2,np.where((bias<=blo)&far,1,0));p=_scene_select({"global":gp,"geometry":g,"corrected":cg},idx);scale=_adaptive_scale(d,p,cg,cue);fixed=np.ones_like(scale)*np.mean(_units(d.observations));q_ad[r]={a:_calibrate(p,d,scale,a) for a in ALPHAS};q_fixed[r]={a:_calibrate(p,d,fixed,a) for a in ALPHAS}
    rows=[];nms=[];coverage=[];decision=[]
    for seed in seeds:
        for ri0,r in enumerate(REGIMES):
            d,_=_sample_scenes(180,123_000_000+seed*100+ri0,r);cue=_sequence_cues(180,123_500_000+seed*100+ri0,r);o=d.observations;a=_ensemble_boxes(abc_models,o);g=_ensemble_boxes(geom_models,o);gp=_mix(o,a,g,np.full((180,4),gw));cg=_correct_geometry(o,cue[:,0],gain);raw=o.raw;fixed_sym=_expand(raw,sym);fixed_asym=_expand(raw,(alr,atb,alr,atb));cm=_confidence_expand(d,conf);vote=_params_mix(raw,o.inflated,g,weights=(1,1,1));wbf=_params_mix(raw,o.inflated,g,weights=(1,.7,.9));rgb_id=residual_id.predict(d);rgb_declared=residual_declared.predict(d);bias=np.abs(cue[:,0]);far=_depth_scene(d).mean(1)>float(np.quantile(iddepth,farq));idx=np.where(bias>=bhi,2,np.where((bias<=blo)&far,1,0));proposed=_scene_select({"global":gp,"geometry":g,"corrected":cg},idx)
            methods={"raw_box":raw,"fixed_symmetric_margin":fixed_sym,"fixed_asymmetric_margin":fixed_asym,"confidence_margin":cm,"box_voting":vote,"weighted_box_fusion":wbf,"residual_gbr_idonly":rgb_id,"residual_gbr_declared":rgb_declared,"abc":a,"geometry_residual":g,"global_fusion":gp,"bias_switch":_scene_select({"global":gp,"corrected":cg},np.where(bias>=bhi,1,0)),"range_bias_switch":proposed};losses=np.column_stack([_scene_mse(x,d.labels,o) for x in methods.values()]);oracle=_scene_select(methods,np.argmin(losses,1));methods["scene_oracle"]=oracle
            for nm,p in methods.items():rows.append(_point_row(seed,r,nm,p,d));nms.append({"data_seed":seed,"regime":r,"method":nm,"scene_loss":float(np.mean(_nms_loss(p,d)))})
            scale=_adaptive_scale(d,proposed,cg,cue);fixed=np.ones_like(scale)*np.mean(_units(o))
            for alpha in ALPHAS:
                for variant,sc,q in (("adaptive",scale,q_ad[r][alpha]),("fixed_width",fixed,q_fixed[r][alpha])):
                    cov,area=_outer_metrics(proposed,d,sc,q);coverage.append({"data_seed":seed,"regime":r,"method":variant,"alpha":alpha,"target":1-alpha,"scene_coverage":cov,"outer_to_gt_area":area})
            for s in range(180):decision.append({"module":"vision","data_seed":seed,"regime":r,"scene":s,"bias":float(cue[s,0]),"far":int(far[s]),"selected_index":int(idx[s]),"proposed_loss":float(_scene_mse(proposed,d.labels,o)[s]),"global_loss":float(_scene_mse(gp,d.labels,o)[s])})
    csv_write(out/"point_metrics.csv",rows);csv_write(out/"nms_metrics.csv",nms);csv_write(out/"coverage_metrics.csv",coverage);csv_write(out/"decision_log.csv",decision);dump_json(out/"selection.json",{"fixed_symmetric":sym,"fixed_asymmetric":[alr,atb,alr,atb],"confidence_k":conf,"global_weight":gw,"residual_gbr_idonly":ri_id,"residual_gbr_declared":ri_declared,"gain":gain,"bias_low":blo,"bias_high":bhi,"far_quantile":farq})
    result={"module":"vision_v10","point_aggregate":_aggregate(rows,["regime","method"],["iou","normalized_mse","recall_region","precision_region","f1_region"]),"nms_aggregate":aggregate(nms,["regime","method"],["scene_loss"]),"coverage_aggregate":aggregate(coverage,["regime","method","alpha"],["scene_coverage","outer_to_gt_area"]),"selection":{"sym":sym,"asym":[alr,atb],"confidence":conf,"global_weight":gw,"gain":gain,"bias_thresholds":[blo,bhi],"far_quantile":farq},"elapsed_seconds":perf_counter()-t0,"limitations":["Synthetic matched-box benchmark, not BDD100K RGB inference.","Standard fusion candidates use the same declared raw/inflated/geometry candidate set.","Range/bias routing and residual_gbr_declared are tuned on declared development regimes; residual_gbr_idonly is the primary fair OOD control."]};dump_json(out/"summary.json",result);return result
