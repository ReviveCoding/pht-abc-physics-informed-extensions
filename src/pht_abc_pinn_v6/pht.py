"""PHT v6: physics-first hierarchical clock and representation routing.

Rule-only, learned-only, hierarchical rule+calibrated-boundary and oracle
comparisons are evaluated on fresh synthetic units.  Frozen v2 clock models
and the same posterior engine are reused so the experiment isolates routing.
"""
from __future__ import annotations

import csv, hashlib, json
from pathlib import Path
from time import perf_counter
import numpy as np

from pht_abc_pinn.nn import MLP
from pht_abc_pinn_v2.pht import (
    NeuralClock, generate_data, nominal_clock, fit_parametric_clock,
    estimate_training_prior, exposure, constrained_ls, HORIZONS,
)
from pht_abc_pinn_v3.pht import posterior_with_evidence, fit_regressor, sensor_features
from pht_abc_pinn_v4.pht import GuardedClock, _head_sensor, _head_health, _head_full
from pht_abc_pinn_v5.pht import SoftmaxRouter, _clock_features, _diagnostics, _prediction_metrics
from pht_abc_pinn_v6.boundary import CalibratedRegretModel, aggregate_seed_rows

CONDITIONS=("id","noisy","heldout_load","heldout_noisy","future_load_shift")
CLOCK_EXPERTS=("parametric","neural","guarded")
HEAD_EXPERTS=("sensor","health","mixed")
ALPHA=.1


def _csv(path, rows):
    if not rows:return
    with Path(path).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def _posterior_experts(obs, clocks, prior):
    means=[];probs=[]
    for c in clocks:
        p=posterior_with_evidence(obs,c,prior,order=128)
        means.append(p["rul"]);probs.append(p["failure_probability"])
    return np.column_stack(means),np.stack(probs,axis=1)


def _hard_clock(pred, prob, feat):
    past=feat[:,0]>0;future=feat[:,1]>0
    out=np.where(past,pred[:,1],np.where(future,pred[:,2],pred[:,1]))
    pr=np.where(past[:,None],prob[:,1,:],np.where(future[:,None],prob[:,2,:],prob[:,1,:]))
    return out,pr


def _clock_boundary_features(feat, weights, hard, soft):
    entropy=-np.sum(weights*np.log(np.maximum(weights,1e-12)),axis=1)
    spread=np.sqrt(np.sum(weights*(soft[:,None]-0.)**0,axis=1)) # fixed length marker; replaced below
    # Expert dispersion is not available in this helper, so use the observable
    # hard-vs-soft contrast plus calibrated router uncertainty descriptors.
    return np.column_stack((feat,weights,entropy,np.abs(soft-hard)/(1+np.abs(hard))))


def _clock_clear_mask(features, hard_soft_diff, thresholds):
    past,future,noise,ratio,dis=features.T
    p_thr,f_thr,n_thr,d_thr=thresholds
    clear_past=past>=p_thr
    clear_future=(past<=1e-15)&(future>=f_thr)
    clear_id=(past<=1e-15)&(future<=1e-15)&(noise<=n_thr)&(dis<=d_thr)&(hard_soft_diff<=d_thr)
    return clear_past|clear_future|clear_id


def _fit_clock_components(seed,parametric,neural,guarded,prior,low,high):
    # Split 1: learned-only soft router.
    fx=[];fp=[];fy=[];fg=[]
    for gi,c in enumerate(CONDITIONS):
        obs,truth=generate_data(100,120_000_000+seed*1000+gi,"nonlinear_clock",c)
        pred,_=_posterior_experts(obs,(parametric,neural,guarded),prior)
        fx.append(_clock_features(obs,low,high,parametric,neural,pred[:,0],pred[:,1]));fp.append(pred);fy.append(truth.rul);fg.append(np.full(len(obs),gi))
    soft=SoftmaxRouter(5,3,l2=.03,worst_weight=.35);soft_info=soft.fit(np.vstack(fx),np.vstack(fp),np.concatenate(fy),np.concatenate(fg))
    # Split 2/3: baseline-relative regret fit and one-sided calibration.
    sets=[]
    for offset,n in ((200,100),(300,100)):
        X=[];D=[];C=[];Y=[]
        for gi,c in enumerate(CONDITIONS):
            obs,truth=generate_data(n,120_000_000+seed*1000+offset+gi,"nonlinear_clock",c)
            pred,prob=_posterior_experts(obs,(parametric,neural,guarded),prior)
            f=_clock_features(obs,low,high,parametric,neural,pred[:,0],pred[:,1])
            hard,_=_hard_clock(pred,prob,f);cand,w=soft.predict(f,pred)
            bf=_clock_boundary_features(f,w,hard,cand)
            delta=(cand-truth.rul)**2-(hard-truth.rul)**2
            X.append(bf);D.append(delta);C.append((f,hard,cand));Y.append(truth.rul)
        sets.append((np.vstack(X),np.concatenate(D),C,np.concatenate(Y)))
    model=CalibratedRegretModel.fit(sets[0][0],sets[0][1],sets[1][0],sets[1][1],alpha=ALPHA,ridge=.05)
    # Clear-region thresholds from the same independent calibration descriptors.
    fcal=np.vstack([x[0] for x in sets[1][2]])
    past_pos=fcal[:,0][fcal[:,0]>0];future_pos=fcal[:,1][fcal[:,1]>0]
    idmask=(fcal[:,0]<=1e-15)&(fcal[:,1]<=1e-15)
    thresholds=(float(np.median(past_pos)) if len(past_pos) else np.inf,
                float(np.median(future_pos)) if len(future_pos) else np.inf,
                float(np.quantile(fcal[idmask,2],.7)) if np.any(idmask) else np.inf,
                float(np.quantile(fcal[idmask,4],.7)) if np.any(idmask) else np.inf)
    return soft,model,thresholds,soft_info


def _clock_experiment(out,seeds):
    rows=[];choices=[];train_rows=[]
    root=Path(__file__).resolve().parents[1]
    for seed in seeds:
        train,_=generate_data(320,seed*1000+101,"nonlinear_clock","id")
        parametric,pinfo=fit_parametric_clock(train);prior=estimate_training_prior(train,nominal_clock)
        ck=root/"results/v2/pht/models"/f"clock_{seed}_nonlinear_clock_11.npz"
        neural=NeuralClock(11);neural.net=MLP.load(ck)
        low,high=float(train.loads.min()),float(train.loads.max());guarded=GuardedClock(parametric,neural,low,high)
        soft,boundary,thresholds,sinfo=_fit_clock_components(seed,parametric,neural,guarded,prior,low,high)
        train_rows.append({"data_seed":int(seed),"soft_router":sinfo,"boundary_q":boundary.q,"clear_thresholds":list(thresholds),"checkpoint":str(ck.relative_to(root)),"sha256":hashlib.sha256(ck.read_bytes()).hexdigest(),"parametric":pinfo})
        for ci,c in enumerate(CONDITIONS):
            obs,truth=generate_data(200,121_000_000+seed*1000+ci,"nonlinear_clock",c)
            pred,prob=_posterior_experts(obs,(parametric,neural,guarded),prior)
            feat=_clock_features(obs,low,high,parametric,neural,pred[:,0],pred[:,1])
            hard,hprob=_hard_clock(pred,prob,feat);cand,w=soft.predict(feat,pred);cprob=np.einsum("ne,neh->nh",w,prob)
            bf=_clock_boundary_features(feat,w,hard,cand);upper=boundary.upper(bf)
            clear=_clock_clear_mask(feat,np.abs(cand-hard)/(1+np.abs(hard)),thresholds)
            use=(~clear)&(upper<0.)
            hier=np.where(use,cand,hard);hpr=np.where(use[:,None],cprob,hprob)
            oracle_use=np.abs(cand-truth.rul)<np.abs(hard-truth.rul);oracle=np.where(oracle_use,cand,hard);opr=np.where(oracle_use[:,None],cprob,hprob)
            methods={"rule_only":(hard,hprob),"learned_only":(cand,cprob),"hierarchical":(hier,hpr),"oracle":(oracle,opr)}
            for j,name in enumerate(CLOCK_EXPERTS):methods[name+"_posterior"]=(pred[:,j],prob[:,j,:])
            for name,(pp,pr) in methods.items():
                rows.append({"data_seed":int(seed),"condition":c,"method":name,**_prediction_metrics(truth.rul,pp,pr),"n_test":len(obs),"candidate_use_rate":float(np.mean(use)) if name=="hierarchical" else (float(np.mean(~clear)) if name=="learned_only" else 0.),"amber_rate":float(np.mean(~clear)),"regret_bound_violation":float(np.mean(((cand-truth.rul)**2-(hard-truth.rul)**2)>upper+1e-12)) if name=="hierarchical" else 0.})
            choices.append({"data_seed":int(seed),"condition":c,"amber_rate":float(np.mean(~clear)),"hierarchical_candidate_rate":float(np.mean(use)),"oracle_candidate_rate":float(np.mean(oracle_use)),"mean_regret_upper":float(np.mean(upper)),"calibration_violation":float(np.mean(((cand-truth.rul)**2-(hard-truth.rul)**2)>upper+1e-12))})
    _csv(out/"clock_hierarchical_metrics.csv",rows);_csv(out/"clock_hierarchical_choices.csv",choices);(out/"clock_hierarchical_training.json").write_text(json.dumps(train_rows,indent=2,allow_nan=False))
    return {"aggregate":aggregate_seed_rows(rows,["condition","method"],["rmse","mae","brier","candidate_use_rate","amber_rate"]),"choices":choices,"training":train_rows,"raw":rows}


def _representation_experiment(out,seeds):
    rows=[];risk_rows=[];choice_rows=[];training=[]
    for seed in seeds:
        base=122_000_000+seed*1000
        A,At=generate_data(320,base+1,"nonlinear_clock","id");Av,Avt=generate_data(120,base+2,"nonlinear_clock","id")
        B,Bt=generate_data(320,base+3,"nonlinear_clock","id");Bv,Bvt=generate_data(120,base+4,"nonlinear_clock","id")
        parametric,_=fit_parametric_clock(A);low,high=float(A.loads.min()),float(A.loads.max())
        enc=[]
        for init in (11,29):
            e,info=fit_regressor(sensor_features(A),np.log(At.tau[:,-1]),sensor_features(Av),np.log(Avt.tau[:,-1]),init);enc.append(e);training.append({"data_seed":int(seed),"component":f"encoder_{init}",**info})
        def hp(obs):
            h=[np.exp(np.clip(e.predict(sensor_features(obs))[:,0],-10,10)) for e in enc]
            return h[0],h[1],np.sqrt(h[0]*h[1])
        hb1,hb2,hb=hp(B);hv1,hv2,hv=hp(Bv)
        heads={}
        specs={"sensor":(_head_sensor(B),_head_sensor(Bv)),"health":(_head_health(B,hb),_head_health(Bv,hv)),"mixed":(_head_full(B,hb),_head_full(Bv,hv))}
        for name,(x,xv) in specs.items():
            head,info=fit_regressor(x,Bt.rul,xv,Bvt.rul,11);heads[name]=head;training.append({"data_seed":int(seed),"component":f"head_{name}",**info})
        # Learned-only router fit.
        dx=[];dp=[];dy=[];dg=[]
        for gi,c in enumerate(CONDITIONS):
            obs,truth=generate_data(100,base+20+gi,"nonlinear_clock",c);h1,h2,h=hp(obs)
            pred=np.column_stack((np.maximum(0,heads["sensor"].predict(_head_sensor(obs))[:,0]),np.maximum(0,heads["health"].predict(_head_health(obs,h))[:,0]),np.maximum(0,heads["mixed"].predict(_head_full(obs,h))[:,0])))
            dx.append(_diagnostics(obs,h1,h2,parametric,low,high));dp.append(pred);dy.append(truth.rul);dg.append(np.full(len(obs),gi))
        soft=SoftmaxRouter(5,3,l2=.04,worst_weight=.5);sinfo=soft.fit(np.vstack(dx),np.vstack(dp),np.concatenate(dy),np.concatenate(dg));training.append({"data_seed":int(seed),"component":"soft_router",**sinfo})
        # Regret fit/calibration and error-ranker data.
        split=[]
        for off in (40,50):
            X=[];D=[];E=[];C=[]
            for gi,c in enumerate(CONDITIONS):
                obs,truth=generate_data(100,base+off+gi,"nonlinear_clock",c);h1,h2,h=hp(obs);diag=_diagnostics(obs,h1,h2,parametric,low,high)
                pred=np.column_stack((np.maximum(0,heads["sensor"].predict(_head_sensor(obs))[:,0]),np.maximum(0,heads["health"].predict(_head_health(obs,h))[:,0]),np.maximum(0,heads["mixed"].predict(_head_full(obs,h))[:,0])))
                cand,w=soft.predict(diag,pred);past=diag[:,0]>0;future=diag[:,1]>0;basepred=pred[:,2].copy();basepred[future]=pred[future,0];basepred[past]=pred[past,1]
                spread=np.std(pred,axis=1);entropy=-np.sum(w*np.log(np.maximum(w,1e-12)),axis=1)
                feat=np.column_stack((diag,w,spread,entropy,np.abs(cand-basepred)/(1+np.abs(basepred))))
                X.append(feat);D.append((cand-truth.rul)**2-(basepred-truth.rul)**2);E.append(np.abs(cand-truth.rul));C.append((diag,pred,cand,w,basepred,truth.rul))
            split.append((np.vstack(X),np.concatenate(D),np.concatenate(E),C))
        boundary=CalibratedRegretModel.fit(split[0][0],split[0][1],split[1][0],split[1][1],alpha=ALPHA,ridge=.05)
        # Error-ranking ridge using both independent development splits.
        xerr=np.vstack((split[0][0],split[1][0]));yerr=np.concatenate((split[0][2],split[1][2]));m=xerr.mean(0);s=np.maximum(xerr.std(0),1e-8);z=(xerr-m)/s;design=np.column_stack((np.ones(len(z)),z));coef=np.linalg.solve(design.T@design+.05*np.diag([0]+[1]*(design.shape[1]-1)),design.T@yerr)
        training.append({"data_seed":int(seed),"component":"regret_boundary","q":boundary.q})
        # Clear ID thresholds: only low-uncertainty in-support cases bypass learned routing.
        diagcal=np.vstack([c0[0] for c0 in split[1][3]]);predcal=np.vstack([c0[1] for c0 in split[1][3]])
        idmask=(diagcal[:,0]<=1e-15)&(diagcal[:,1]<=1e-15)
        uth=float(np.quantile(diagcal[idmask,2],.5));rth=float(np.quantile(diagcal[idmask,4],.5));spth=float(np.quantile(np.std(predcal[idmask],axis=1),.5))
        for ci,c in enumerate(CONDITIONS):
            obs,truth=generate_data(200,base+70+ci,"nonlinear_clock",c);h1,h2,h=hp(obs);diag=_diagnostics(obs,h1,h2,parametric,low,high)
            pred=np.column_stack((np.maximum(0,heads["sensor"].predict(_head_sensor(obs))[:,0]),np.maximum(0,heads["health"].predict(_head_health(obs,h))[:,0]),np.maximum(0,heads["mixed"].predict(_head_full(obs,h))[:,0])))
            cand,w=soft.predict(diag,pred);past=diag[:,0]>0;future=diag[:,1]>0;basepred=pred[:,2].copy();basepred[future]=pred[future,0];basepred[past]=pred[past,1]
            spread=np.std(pred,axis=1);entropy=-np.sum(w*np.log(np.maximum(w,1e-12)),axis=1);feat=np.column_stack((diag,w,spread,entropy,np.abs(cand-basepred)/(1+np.abs(basepred))))
            clear=(~past)&(~future)&(diag[:,2]<=uth)&(diag[:,4]<=rth)&(spread<=spth)
            upper=boundary.upper(feat);use=(~clear)&(upper<0.);hier=np.where(use,cand,basepred);oracle_use=np.abs(cand-truth.rul)<np.abs(basepred-truth.rul);oracle=np.where(oracle_use,cand,basepred)
            methods={"rule_only":basepred,"learned_only":cand,"hierarchical":hier,"oracle":oracle,"sensor_only":pred[:,0],"health_only":pred[:,1],"mixed":pred[:,2]}
            for name,pp in methods.items():rows.append({"data_seed":int(seed),"condition":c,"method":name,**_prediction_metrics(truth.rul,pp),"n_test":len(obs),"candidate_use_rate":float(np.mean(use)) if name=="hierarchical" else 0.,"amber_rate":float(np.mean(~clear))})
            choice_rows.append({"data_seed":int(seed),"condition":c,"amber_rate":float(np.mean(~clear)),"hierarchical_candidate_rate":float(np.mean(use)),"oracle_candidate_rate":float(np.mean(oracle_use)),"calibration_violation":float(np.mean(((cand-truth.rul)**2-(basepred-truth.rul)**2)>upper+1e-12))})
            # Learned error ranker for the hierarchical output.
            ez=(feat-m)/s;ehat=np.column_stack((np.ones(len(ez)),ez))@coef;order=np.argsort(ehat)
            for cov in (1.,.9,.8):
                keep=order[:max(1,int(np.ceil(len(order)*cov)))]
                risk_rows.append({"data_seed":int(seed),"condition":c,"coverage":cov,"rmse":float(np.sqrt(np.mean((hier[keep]-truth.rul[keep])**2))),"mae":float(np.mean(np.abs(hier[keep]-truth.rul[keep]))),"mean_predicted_error":float(np.mean(ehat[keep])),"n_kept":len(keep)})
    _csv(out/"representation_hierarchical_metrics.csv",rows);_csv(out/"representation_hierarchical_choices.csv",choice_rows);_csv(out/"representation_error_risk.csv",risk_rows);(out/"representation_hierarchical_training.json").write_text(json.dumps(training,indent=2,allow_nan=False))
    return {"aggregate":aggregate_seed_rows(rows,["condition","method"],["rmse","mae","candidate_use_rate","amber_rate"]),"selective":aggregate_seed_rows(risk_rows,["condition","coverage"],["rmse","mae","mean_predicted_error"]),"choices":choice_rows,"training":training,"raw":rows}


def run_experiment(output_dir,seeds):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);start=perf_counter()
    clock=_clock_experiment(out,seeds);representation=_representation_experiment(out,seeds)
    result={"module":"pht_v6","config":{"seeds":list(map(int,seeds)),"conditions":list(CONDITIONS),"alpha":ALPHA},"clock":clock,"representation":representation,"elapsed_seconds":perf_counter()-start,"limitations":["Synthetic cumulative-exposure proxy, not original PHT LSTM/C-MAPSS.","Boundary regret calibration is marginal for the declared development/test mechanisms.","The error ranker is exploratory and not a formal selective-risk guarantee."]}
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False));return result
