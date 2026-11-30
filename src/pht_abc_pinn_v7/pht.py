"""v7 PHT: candidate improvement, direct expert selection and group calibration."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.optimize import minimize

from pht_abc_pinn.nn import MLP
from pht_abc_pinn_v2.pht import (
    NeuralClock, generate_data, fit_parametric_clock, estimate_training_prior,
    nominal_clock, exposure, constrained_ls, physical_predict, HORIZONS,
)
from pht_abc_pinn_v3.pht import posterior_with_evidence, fit_regressor, sensor_features
from pht_abc_pinn_v4.pht import GuardedClock,_head_sensor,_head_health,_head_full
from pht_abc_pinn_v5.pht import _clock_features,_diagnostics,_prediction_metrics
from pht_abc_pinn_v7.common import (
    CONDITIONS,GroupErrorModel,PairwiseMarginModel,observable_group,
    aggregate,csv_write,dump_json,gap_record,
)

CLOCK_NAMES=("parametric","neural","guarded","compact","local")
HEAD_NAMES=("physical","sensor","health","mixed")


class CompactResidualClock:
    """Parametric tail plus smooth residual exactly zero outside train support."""
    def __init__(self,gamma,low,high,coef):
        self.gamma=float(gamma);self.low=float(low);self.high=float(high);self.coef=np.asarray(coef,float)
        self.centers=np.linspace(low,high,len(self.coef))
        self.width=max((high-low)/(max(1,len(self.coef)-1))*1.6,1e-3)
    def _basis(self,l):
        x=np.asarray(l,float)[...,None];z=np.abs((x-self.centers)/self.width)
        b=np.where(z<1,(1-z*z)**2,0.)
        # Remove linear component approximately over the training interval.
        return b
    def __call__(self,l):
        l=np.asarray(l,float);r=self._basis(l)@self.coef
        inside=(l>=self.low)&(l<=self.high);r=np.where(inside,r,0.)
        return np.exp(self.gamma*l+r)


def fit_compact_clock(train,parametric_info,n_basis=5):
    gamma=float(parametric_info["gamma"]);low=float(train.loads.min());high=float(train.loads.max())
    def make(theta):return CompactResidualClock(gamma,low,high,theta)
    def objective(theta):
        clock=make(theta);tau=exposure(train,clock);d,k=constrained_ls(tau,train.sensor)
        mse=np.mean((d[:,None]+k[:,None]*tau-train.sensor)**2)
        # Smoothness and residual-size regularization.
        curv=np.sum(np.diff(theta,2)**2) if len(theta)>2 else 0.
        return mse/train.noise_sd**2+.05*np.mean(theta**2)+.02*curv
    res=minimize(objective,np.zeros(n_basis),method="L-BFGS-B",bounds=[(-.7,.7)]*n_basis,options={"maxiter":250,"ftol":1e-11})
    return make(res.x),{"success":bool(res.success),"objective":float(res.fun),"coef":res.x.tolist(),"iterations":int(res.nit)}


def local_adapt_predict(obs,base_clock):
    """Fast per-unit slope adaptation on observed past-load OOD.

    A small deterministic grid is used so the profile fit remains cheap and
    reproducible. Units without past-support shift use the global compact clock.
    """
    base=physical_predict(obs,base_clock)["rul"].copy()
    low=float(np.min(obs.loads)); high=float(np.max(obs.loads))
    # Adapt only clearly shifted positive-load histories in this generator.
    adapt=np.max(obs.loads,axis=1)>.7
    if not np.any(adapt): return base
    ids=np.flatnonzero(adapt);sub=obs.subset(ids);mid=np.mean(sub.loads,axis=1,keepdims=True)
    deltas=np.linspace(-.35,.35,9);best_sse=np.full(len(ids),np.inf);best_rul=base[ids].copy()
    dt=np.diff(sub.times,axis=1);base_speed=base_clock(sub.loads)
    for delta in deltas:
        speed=base_speed*np.exp(delta*(sub.loads-mid))
        tau=np.column_stack((np.zeros(len(sub)),np.cumsum(dt*speed,axis=1)))
        d,k=constrained_ls(tau,sub.sensor);sse=np.mean((d[:,None]+k[:,None]*tau-sub.sensor)**2,axis=1)+.2*delta*delta*sub.noise_sd**2
        future_speed=base_clock(sub.future_load)*np.exp(delta*(sub.future_load-mid[:,0]))
        rul=np.maximum(0,((1-d)/k-tau[:,-1])/future_speed)
        take=sse<best_sse;best_sse[take]=sse[take];best_rul[take]=rul[take]
    base[ids]=best_rul
    return base


def posterior_predictions(obs,clocks,prior):
    means=[];probs=[];width=[]
    for c in clocks:
        p=posterior_with_evidence(obs,c,prior,order=96)
        means.append(p["rul"]);probs.append(p["failure_probability"])
        # No posterior quantile in legacy API: use failure-probability dispersion as observable proxy.
        width.append(np.std(p["failure_probability"],axis=1))
    return np.column_stack(means),np.stack(probs,axis=1),np.column_stack(width)


def clock_feature_matrix(obs,low,high,parametric,neural,pred,width):
    base=_clock_features(obs,low,high,parametric,neural,pred[:,0],pred[:,1])
    return np.column_stack((base,pred,np.std(pred,axis=1),width))


def fit_expert_error_models(seed,make_data,expert_fn,feature_fn,n_experts):
    fits=[];cals=[]
    for off,target in ((100,fits),(200,cals)):
        X=[];P=[];Y=[];G=[]
        for ci,c in enumerate(CONDITIONS):
            obs,truth=make_data(120,off+ci,c);pred=expert_fn(obs);feat=feature_fn(obs,pred)
            X.append(feat);P.append(pred);Y.append(truth.rul);G.append(observable_group(feat))
        target.extend([np.vstack(X),np.vstack(P),np.concatenate(Y),np.concatenate(G)])
    xfit,pfit,yfit,gfit=fits;xcal,pcal,ycal,gcal=cals
    models=[]
    for j in range(n_experts):
        models.append(GroupErrorModel.fit(xfit,np.abs(pfit[:,j]-yfit),gfit,xcal,np.abs(pcal[:,j]-ycal),gcal,alpha=.1,ridge=.15))
    return models


def choose_by_error(models,x,pred,groups,baseline_index=None,id_shield=.0):
    upper=np.column_stack([m.upper(x,groups) for m in models]);idx=np.argmin(upper,axis=1)
    if baseline_index is not None:
        ids=np.asarray(groups)=="id";gain=upper[:,baseline_index]-upper[np.arange(len(idx)),idx]
        idx[ids&(gain<id_shield)]=baseline_index
    return pred[np.arange(len(idx)),idx],idx,upper


def _clock_experiment(out,seeds):
    root=Path(__file__).resolve().parents[1];rows=[];choices=[];gaps=[];training=[]
    for seed in seeds:
        train,_=generate_data(320,seed*1000+101,"nonlinear_clock","id")
        param,pinfo=fit_parametric_clock(train);prior=estimate_training_prior(train,nominal_clock)
        ck=root/"results/v2/pht/models"/f"clock_{seed}_nonlinear_clock_11.npz";neural=NeuralClock(11);neural.net=MLP.load(ck)
        low,high=float(train.loads.min()),float(train.loads.max());guarded=GuardedClock(param,neural,low,high);compact,cinfo=fit_compact_clock(train,pinfo)
        clocks=(param,neural,guarded,compact)
        def make_data(n,off,c):return generate_data(n,210_000_000+seed*10000+off,"nonlinear_clock",c)
        def experts(obs):
            pred,_,_=posterior_predictions(obs,clocks,prior);local=local_adapt_predict(obs,compact)
            return np.column_stack((pred,local))
        def features(obs,pred):
            _,_,w=posterior_predictions(obs,clocks,prior)
            return clock_feature_matrix(obs,low,high,param,neural,pred[:,:4],w)
        models=fit_expert_error_models(seed,make_data,experts,features,len(CLOCK_NAMES))
        training.append({"data_seed":seed,"parametric":pinfo,"compact":cinfo,"checkpoint":str(ck.relative_to(root)),"sha256":hashlib.sha256(ck.read_bytes()).hexdigest(),"q_by_expert":[m.q_by_group for m in models]})
        for ci,c in enumerate(CONDITIONS):
            obs,truth=make_data(200,400+ci,c);t0=perf_counter();pred=experts(obs);feat=features(obs,pred);groups=observable_group(feat);sel,idx,upper=choose_by_error(models,feat,pred,groups);elapsed=perf_counter()-t0
            past=feat[:,0]>0;future=(~past)&(feat[:,1]>0);hard=np.where(past,pred[:,1],np.where(future,pred[:,2],pred[:,1]))
            oracle_idx=np.argmin(np.abs(pred-truth.rul[:,None]),axis=1);oracle=pred[np.arange(len(pred)),oracle_idx]
            methods={"hard_router":hard,"v7_selector":sel,"oracle_all":oracle}
            for j,nm in enumerate(CLOCK_NAMES):methods[nm]=pred[:,j]
            for nm,pp in methods.items():
                rows.append({"data_seed":seed,"condition":c,"method":nm,**_prediction_metrics(truth.rul,pp),"n_test":len(obs),"inference_seconds":elapsed if nm=="v7_selector" else 0.})
            choices.append({"data_seed":seed,"condition":c,"selection_rates":{CLOCK_NAMES[j]:float(np.mean(idx==j)) for j in range(len(CLOCK_NAMES))},"oracle_rates":{CLOCK_NAMES[j]:float(np.mean(oracle_idx==j)) for j in range(len(CLOCK_NAMES))},"mean_selected_upper":float(np.mean(upper[np.arange(len(idx)),idx]))})
            gaps.append({"data_seed":seed,"condition":c,**gap_record((hard-truth.rul)**2,(sel-truth.rul)**2,(oracle-truth.rul)**2,0.,elapsed)})
    csv_write(out/"clock_metrics.csv",rows);csv_write(out/"clock_choices.csv",choices);csv_write(out/"clock_gap_audit.csv",gaps);dump_json(out/"clock_training.json",training)
    return {"aggregate":aggregate(rows,["condition","method"],["rmse","mae"]),"choices":choices,"gaps":gaps,"training":training,"raw":rows}


def _representation_experiment(out,seeds):
    rows=[];choices=[];risk=[];gaps=[];training=[]
    for seed in seeds:
        base=220_000_000+seed*10000
        A,At=generate_data(320,base+1,"nonlinear_clock","id");Av,Avt=generate_data(120,base+2,"nonlinear_clock","id")
        B,Bt=generate_data(320,base+3,"nonlinear_clock","id");Bv,Bvt=generate_data(120,base+4,"nonlinear_clock","id")
        param,pinfo=fit_parametric_clock(A);prior=estimate_training_prior(A,nominal_clock);low,high=float(A.loads.min()),float(A.loads.max())
        enc=[]
        for init in (11,29):
            e,info=fit_regressor(sensor_features(A),np.log(At.tau[:,-1]),sensor_features(Av),np.log(Avt.tau[:,-1]),init);enc.append(e);training.append({"data_seed":seed,"component":f"encoder_{init}",**info})
        def hp(obs):
            h=[np.exp(np.clip(e.predict(sensor_features(obs))[:,0],-10,10)) for e in enc]
            return h[0],h[1],np.sqrt(h[0]*h[1])
        hb1,hb2,hb=hp(B);hv1,hv2,hv=hp(Bv);heads={}
        for name,(x,xv) in {"sensor":(_head_sensor(B),_head_sensor(Bv)),"health":(_head_health(B,hb),_head_health(Bv,hv)),"mixed":(_head_full(B,hb),_head_full(Bv,hv))}.items():
            head,info=fit_regressor(x,Bt.rul,xv,Bvt.rul,11);heads[name]=head;training.append({"data_seed":seed,"component":f"head_{name}",**info})
        def make_data(n,off,c):return generate_data(n,base+1000+off,"nonlinear_clock",c)
        def experts(obs):
            h1,h2,h=hp(obs);phys=posterior_with_evidence(obs,param,prior,order=96)["rul"]
            s=np.maximum(0,heads["sensor"].predict(_head_sensor(obs))[:,0]);hh=np.maximum(0,heads["health"].predict(_head_health(obs,h))[:,0]);m=np.maximum(0,heads["mixed"].predict(_head_full(obs,h))[:,0])
            return np.column_stack((phys,s,hh,m)),(h1,h2,h)
        def features(obs,pred,hpack):
            h1,h2,h=hpack;diag=_diagnostics(obs,h1,h2,param,low,high)
            return np.column_stack((diag,pred,np.std(pred,axis=1),np.abs(pred[:,1]-pred[:,2]),np.abs(pred[:,3]-pred[:,0])))
        # Fit expert error models with independent fit/calibration data.
        fit=[];cal=[]
        for off,target in ((100,fit),(200,cal)):
            X=[];P=[];Y=[];G=[]
            for ci,c in enumerate(CONDITIONS):
                obs,truth=make_data(120,off+ci,c);pred,hp0=experts(obs);feat=features(obs,pred,hp0)
                X.append(feat);P.append(pred);Y.append(truth.rul);G.append(observable_group(feat))
            target.extend([np.vstack(X),np.vstack(P),np.concatenate(Y),np.concatenate(G)])
        xfit,pfit,yfit,gfit=fit;xcal,pcal,ycal,gcal=cal
        models=[GroupErrorModel.fit(xfit,np.abs(pfit[:,j]-yfit),gfit,xcal,np.abs(pcal[:,j]-ycal),gcal,alpha=.1,ridge=.15) for j in range(4)]
        # Dedicated absolute-error ranker for the selected prediction.
        base_sel,_,_=choose_by_error(models,xfit,pfit,gfit,baseline_index=3,id_shield=.03)
        ranker=GroupErrorModel.fit(xfit,np.abs(base_sel-yfit),gfit,xcal,np.abs(choose_by_error(models,xcal,pcal,gcal,baseline_index=3,id_shield=.03)[0]-ycal),gcal,alpha=.1,ridge=.1)
        training.append({"data_seed":seed,"component":"direct_selector","q_by_expert":[m.q_by_group for m in models],"ranker_q":ranker.q_by_group,"parametric":pinfo})
        for ci,c in enumerate(CONDITIONS):
            obs,truth=make_data(200,400+ci,c);pred,hp0=experts(obs);feat=features(obs,pred,hp0);groups=observable_group(feat);sel,idx,upper=choose_by_error(models,feat,pred,groups,baseline_index=3,id_shield=.03)
            rule=pred[:,3].copy();past=feat[:,0]>0;future=(~past)&(feat[:,1]>0);rule[past]=pred[past,2];rule[future]=pred[future,1]
            oracle_idx=np.argmin(np.abs(pred-truth.rul[:,None]),axis=1);oracle=pred[np.arange(len(pred)),oracle_idx]
            methods={"rule_only":rule,"v7_selector":sel,"oracle_all":oracle,"physical":pred[:,0],"sensor":pred[:,1],"health":pred[:,2],"mixed":pred[:,3]}
            for nm,pp in methods.items():rows.append({"data_seed":seed,"condition":c,"method":nm,**_prediction_metrics(truth.rul,pp),"n_test":len(obs)})
            choices.append({"data_seed":seed,"condition":c,"selection_rates":{HEAD_NAMES[j]:float(np.mean(idx==j)) for j in range(4)},"oracle_rates":{HEAD_NAMES[j]:float(np.mean(oracle_idx==j)) for j in range(4)}})
            gaps.append({"data_seed":seed,"condition":c,**gap_record((rule-truth.rul)**2,(sel-truth.rul)**2,(oracle-truth.rul)**2)})
            err_upper=ranker.upper(feat,groups);order=np.argsort(err_upper)
            for cov in (1.,.9,.8):
                keep=order[:max(1,int(np.ceil(cov*len(order))))]
                risk.append({"data_seed":seed,"condition":c,"coverage":cov,"rmse":float(np.sqrt(np.mean((sel[keep]-truth.rul[keep])**2))),"mae":float(np.mean(np.abs(sel[keep]-truth.rul[keep]))),"mean_error_upper":float(np.mean(err_upper[keep])),"n_kept":len(keep)})
    csv_write(out/"representation_metrics.csv",rows);csv_write(out/"representation_choices.csv",choices);csv_write(out/"representation_gap_audit.csv",gaps);csv_write(out/"representation_selective.csv",risk);dump_json(out/"representation_training.json",training)
    return {"aggregate":aggregate(rows,["condition","method"],["rmse","mae"]),"selective":aggregate(risk,["condition","coverage"],["rmse","mae","mean_error_upper"]),"choices":choices,"gaps":gaps,"training":training,"raw":rows}


def run_experiment(output_dir,seeds):
    import os,subprocess,sys
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);start=perf_counter();clock_parts=[];rep_parts=[]
    procs=[];seed_dirs=[]
    for seed in seeds:
        sd=out/f"seed_{seed}";sd.mkdir(parents=True,exist_ok=True);seed_dirs.append((seed,sd))
        env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
        procs.append(subprocess.Popen([sys.executable,"-m","pht_abc_pinn_v7.pht_worker","--out",str(sd),"--seed",str(seed)],env=env))
    for proc in procs:
        if proc.wait()!=0: raise subprocess.CalledProcessError(proc.returncode,proc.args)
    for seed,sd in seed_dirs:
        part=json.loads((sd/"seed_summary.json").read_text());clock_parts.append(part["clock"]);rep_parts.append(part["representation"])
    def merge(parts,kind):
        raw=sum((p.get("raw",[]) for p in parts),[]);choices=sum((p.get("choices",[]) for p in parts),[]);gaps=sum((p.get("gaps",[]) for p in parts),[]);training=sum((p.get("training",[]) for p in parts),[])
        if kind=="clock":
            csv_write(out/"clock_metrics.csv",raw);csv_write(out/"clock_choices.csv",choices);csv_write(out/"clock_gap_audit.csv",gaps);dump_json(out/"clock_training.json",training)
            return {"aggregate":aggregate(raw,["condition","method"],["rmse","mae"]),"choices":choices,"gaps":gaps,"training":training,"raw":raw}
        csv_write(out/"representation_metrics.csv",raw);csv_write(out/"representation_choices.csv",choices);csv_write(out/"representation_gap_audit.csv",gaps);dump_json(out/"representation_training.json",training)
        return {"aggregate":aggregate(raw,["condition","method"],["rmse","mae"]),"selective_by_seed":sum((p.get("selective",[]) for p in parts),[]),"choices":choices,"gaps":gaps,"training":training,"raw":raw}
    clock=merge(clock_parts,"clock");rep=merge(rep_parts,"representation")
    result={"module":"pht_v7","config":{"seeds":list(map(int,seeds)),"conditions":list(CONDITIONS)},"clock":clock,"representation":rep,"elapsed_seconds":perf_counter()-start,"limitations":["Synthetic cumulative-exposure proxy, not original PHT LSTM/C-MAPSS.","Expert selectors are calibrated for declared observable groups and do not cover unknown shift mechanisms.","Local clock adaptation is a low-dimensional profile fit, not a full hierarchical Bayesian update."]}
    dump_json(out/"summary.json",result);return result

