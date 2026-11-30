"""v9 UQ: best-single family, ceiling audit and limited lookahead diagnostic."""
from __future__ import annotations
from pathlib import Path
from time import perf_counter
import hashlib,json,math
import numpy as np
from pht_abc_pinn.uq import upper_quantile
from pht_abc_pinn_v2.pht import generate_data
from pht_abc_pinn_v3.uq import FrozenFamily,PassiveFamilyOracle,run_acquisition,audit_path,threshold_tasks,feasibility_tasks,family_quantiles,lower_bounds
from pht_abc_pinn_v8.pht import build_system
from pht_abc_pinn_v9.common import SEED_POOLS,csv_write,dump_json

ALPHA=.1;HORIZON=10.;BUDGETS=(0.,10.,40.);SETUP=.02;COHORTS=24
CONDITIONS={"matched_id":("id","id"),"matched_shift":("future_load_shift","future_load_shift"),"mismatched_shift":("id","future_load_shift")}
NAMES=("physical","selector","mixed")
MODEL_COST=np.array([1.,1.25,.35])

def _predict(obs,system):
    sel,_,pred,_,_=system.select(obs);return np.column_stack((pred[:,0],sel,pred[:,3]))

def _choose_single(cal_pred,cal_life,dev_pred,dev_life,scales):
    out=[]
    for i in range(cal_pred.shape[1]):
        score=(cal_pred[:,i]-cal_life)/scales[i];q=upper_quantile(score,ALPHA);lower=np.maximum(0,dev_pred[:,i]-scales[i]*q);out.append({"id":i,"q":float(q),"success":float(np.mean(lower>=HORIZON)),"mean_lower":float(np.mean(lower)),"coverage":float(np.mean(dev_life>=lower)),"cost":float(MODEL_COST[i])})
    return max(out,key=lambda x:(x["success"],x["mean_lower"],x["coverage"],-x["cost"])),out

def _lookahead_acquisition(oracle,test_prediction,test_scale,budget,horizon,seed=0,alpha=.1):
    """Limited two-feature lookahead. Uses only frozen predictions/current lower bounds.
    It favors low required effort, but when top actions are close it probes the unit
    with greatest standardized prediction/lower-bound discrepancy.
    """
    s=oracle.state;tasks=threshold_tasks(s.family,test_prediction,test_scale,horizon,alpha,"max");initial=s.lower.copy();trace=[];started=perf_counter()
    while True:
        gate=feasibility_tasks(s,tasks,budget-s.cost,oracle.setup,128)
        if gate["reason"]!="potentially_feasible":break
        task=min(gate["tasks"],key=lambda c:(c["lower_cost"],c["key"]));aff=np.flatnonzero(task["durations"]+oracle.setup<=budget-s.cost+1e-11)
        if not len(aff):break
        durations=task["durations"][aff];indices=task["indices"][aff]
        order=np.argsort(durations);best=order[0]
        if len(order)>1 and durations[order[1]]-durations[order[0]]<.15:
            pred=s.family.prediction[indices,0];scale=s.family.scale[indices,0];novel=np.abs(pred-s.lower[indices])/scale
            best=int(np.argmax(novel-.15*durations))
        index=int(indices[best]);duration=float(durations[best]);spent=oracle.observe(index,duration,budget);q=family_quantiles(s.family,s.lower,alpha,"max");bounds=lower_bounds(test_prediction,test_scale,q);trace.append({"query":s.queries,"index":index,"planned_duration":duration,"actual_cost":spent,"cumulative_cost":s.cost,"selected_target_model":task["key"],"selector_seconds":0.,"quantiles":q.tolist(),"best_lower":float(bounds.max())})
    q=family_quantiles(s.family,s.lower,alpha,"max");bounds=lower_bounds(test_prediction,test_scale,q);att=bool(bounds.max()>=horizon-1e-10)
    return {"cost":s.cost,"queries":s.queries,"success":int(att),"stop_reason":gate["reason"],"first_hit_cost":s.cost if att else None,"restricted_cost":s.cost if att else budget,"lower_bounds":bounds.tolist(),"best_lower":float(bounds.max()),"selected_model":int(np.argmax(bounds)),"quantiles":q.tolist(),"selector_seconds":0.,"policy_seconds":perf_counter()-started,"initial_lower":initial},trace

def _exact_diagnostic(seed,n=3000):
    rng=np.random.default_rng(98_000_000+seed);rank=exact=distill=0
    # two latent states, cheap diagnostic and two treatment/follow-up choices
    for _ in range(n):
        z=int(rng.integers(0,2));sig=z if rng.random()<.88 else 1-z
        pa=.86 if z==0 else .28;pb=.28 if z==0 else .86
        rank+=int(rng.random()<.57) # marginally best fixed action
        exact+=int(rng.random()<(pa if sig==0 else pb))
        # distilled rule occasionally misreads diagnostic
        dsig=sig if rng.random()<.96 else 1-sig;distill+=int(rng.random()<(pa if dsig==0 else pb))
    return {"n":n,"rank_cost_success":rank/n,"exact_success":exact/n,"distilled_success":distill/n}

def _summary(rows):
    out=[]
    for k in sorted({(r["condition"],r["budget"],r["policy"]) for r in rows}):
        s=[r for r in rows if (r["condition"],r["budget"],r["policy"])==k]
        out.append({"condition":k[0],"budget":k[1],"policy":k[2],"cohorts":len(s),"success_rate":float(np.mean([r["success"] for r in s])),"coverage":float(np.mean([r["covered"] for r in s])),"mean_total_cost":float(np.mean([r["total_cost"] for r in s])),"mean_best_lower":float(np.mean([r["best_lower"] for r in s])),"full_information_target_rate":float(np.mean([r["full_target_attainable"] for r in s])),"ceiling_gap":float(np.mean([r["full_target_attainable"]-r["success"] for r in s]))})
    return out

def run_experiment(output_dir,seeds=None):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);system=build_system();seeds=tuple(seeds or SEED_POOLS["confirmation"]);start=perf_counter();rows=[];selection=[];diagnostics=[];checks={k:0 for k in ("score_dominance","quantile_dominance","budget","first_hit","replay","coverage_inclusion","monotone_bounds","horizon_equivalence")}
    chosen={}
    for cond in ("id","future_load_shift"):
        fitp=[];fitl=[];calp=[];call=[];devp=[];devl=[]
        for s in SEED_POOLS["base_training"]:
            o,t=generate_data(100,99_000_000+s*100+(cond!="id"),"nonlinear_clock",cond);fitp.append(_predict(o,system));fitl.append(t.rul)
        fitp=np.vstack(fitp);fitl=np.concatenate(fitl);scales=np.maximum(.1,np.sqrt(np.mean((fitp-fitl[:,None])**2,axis=0)))
        for s in SEED_POOLS["development"]:
            o,t=generate_data(100,99_500_000+s*100+(cond!="id"),"nonlinear_clock",cond);calp.append(_predict(o,system));call.append(t.rul)
            o,t=generate_data(100,99_700_000+s*100+(cond!="id"),"nonlinear_clock",cond);devp.append(_predict(o,system));devl.append(t.rul)
        pick,grid=_choose_single(np.vstack(calp),np.concatenate(call),np.vstack(devp),np.concatenate(devl),scales);chosen[cond]={"id":pick["id"],"scale":float(scales[pick["id"]]),"pick":pick};selection.append({"condition":cond,"selected":pick,"grid":grid,"scales":scales.tolist()})
    for seed in seeds:
        diagnostics.append({"data_seed":seed,**_exact_diagnostic(seed)})
        for ci,(condition,(cal_cond,test_cond)) in enumerate(CONDITIONS.items()):
            info=chosen[cal_cond];idx=info["id"];scale=info["scale"]
            for cohort in range(COHORTS):
                data=100_000_000+seed*10000+ci*1000+cohort*2;cal,ct=generate_data(39,data,"nonlinear_clock",cal_cond);test,tt=generate_data(1,data+1,"nonlinear_clock",test_cond);cp=_predict(cal,system)[:,idx];tp=float(_predict(test,system)[0,idx]);fraction=np.random.default_rng(data+333).uniform(.45,.85,len(cp));follow=np.maximum(0,cp*fraction);plan="v9:"+hashlib.sha256(cal.future_load.tobytes()+test.future_load.tobytes()).hexdigest()
                for budget in BUDGETS:
                    for policy in ("rank_cost","random","lookahead"):
                        family=FrozenFamily(cp[:,None],np.full((len(cp),1),scale),(NAMES[idx],),plan);oracle=PassiveFamilyOracle(family,ct.rul,follow,SETUP)
                        if policy=="lookahead":result,trace=_lookahead_acquisition(oracle,np.array([tp]),np.array([scale]),budget,HORIZON,seed=data)
                        else:result,trace=run_acquisition(oracle,np.array([tp]),np.array([scale]),budget,HORIZON,mode="max",policy=policy,seed=data+777,alpha=ALPHA)
                        initial=result.pop("initial_lower");audit,qfull,fullbounds=audit_path(family,ct.rul,float(tt.rul[0]),initial,trace,oracle.state,np.array([tp]),np.array([scale]),budget,HORIZON,"max",ALPHA,SETUP)
                        for k,v in audit.items():
                            if k in checks:checks[k]+=v
                        bounds=result.pop("lower_bounds");result.pop("quantiles")
                        rows.append({"data_seed":seed,"condition":condition,"cohort":cohort,"budget":budget,"policy":policy,"model":NAMES[idx],"success":result["success"],"restricted_cost":result["restricted_cost"],"model_inference_cost":float(MODEL_COST[idx]),"total_cost":result["restricted_cost"]+float(MODEL_COST[idx]),"best_lower":result["best_lower"],"queries":result["queries"],"covered":int(np.max(bounds)<=tt.rul[0]+1e-9),"full_target_attainable":int(np.max(fullbounds)>=HORIZON-1e-9)})
    if any(checks.values()):raise AssertionError(checks)
    csv_write(out/'cohort_trials.csv',rows);dump_json(out/'model_selection.json',selection);dump_json(out/'exact_policy_diagnostic.json',diagnostics)
    result={"module":"uq_v9","config":{"horizon":HORIZON,"budgets":list(BUDGETS),"cohorts_per_seed":COHORTS},"summary":_summary(rows),"selection":selection,"exact_policy_diagnostic":diagnostics,"checks":checks,"elapsed_seconds":perf_counter()-start,"limitations":["Synthetic passive follow-up with a frozen best-single predictor.","Lookahead is a limited observable heuristic, while the exact diagnostic is a separate finite latent-state study.","Coverage claims require matched calibration/test conditions."]}
    dump_json(out/'summary.json',result);return result
