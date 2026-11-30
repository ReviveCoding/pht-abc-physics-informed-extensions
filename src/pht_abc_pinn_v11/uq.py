"""v11 experiment 7: cohort-scaling and policy-power audit."""
from __future__ import annotations
from pathlib import Path
from time import perf_counter
import hashlib
import numpy as np
from pht_abc_pinn_v2.pht import generate_data
from pht_abc_pinn_v3.uq import FrozenFamily,PassiveFamilyOracle,run_acquisition,audit_path,threshold_tasks,feasibility_tasks,family_quantiles,lower_bounds
from pht_abc_pinn.uq import upper_quantile
from pht_abc_pinn_v2.pht import physical_predict
from pht_abc_pinn_v9.uq import _exact_diagnostic,ALPHA,HORIZON,SETUP
from .pht import build_clock_system
NAMES=("parametric","neural","tri_regime")
MODEL_COST=np.array([.35,.8,1.0])
def _predict(obs,system):
    z=np.column_stack([physical_predict(obs,c)["rul"] for c in (system.param,system.neural,system.guarded,system.compact)])
    past=(np.max(obs.loads,1)>.7)|(np.min(obs.loads,1)<-.7);future=(~past)&((obs.future_load>.7)|(obs.future_load<-.7));tri=z[np.arange(len(z)),np.where(past,1,np.where(future,2,3))]
    return np.column_stack((z[:,0],z[:,1],tri))
def _choose_single(cal_pred,cal_life,dev_pred,dev_life,scales):
    out=[]
    for i in range(cal_pred.shape[1]):
        score=(cal_pred[:,i]-cal_life)/scales[i];q=upper_quantile(score,ALPHA);lower=np.maximum(0,dev_pred[:,i]-scales[i]*q);out.append({"id":i,"q":float(q),"success":float(np.mean(lower>=HORIZON)),"mean_lower":float(np.mean(lower)),"coverage":float(np.mean(dev_life>=lower)),"cost":float(MODEL_COST[i])})
    return max(out,key=lambda x:(x["success"],x["mean_lower"],x["coverage"],-x["cost"])),out
from .common import SEED_POOLS,csv_write,dump_json,aggregate,paired_ci
BUDGETS=(10.,20.,40.,60.);COHORTS=12
CONDITIONS={"matched_id":("id","id"),"matched_shift":("future_load_shift","future_load_shift")}
POLICIES=("random","cheapest_first","shortest_effort","largest_deficit","rank_cost","myopic_voi")
def _custom(oracle,test_prediction,test_scale,budget,horizon,policy,seed=0):
    s=oracle.state;tasks=threshold_tasks(s.family,test_prediction,test_scale,horizon,ALPHA,"max");initial=s.lower.copy();trace=[];rng=np.random.default_rng(seed);first=None
    while True:
        gate=feasibility_tasks(s,tasks,budget-s.cost,oracle.setup,128)
        if gate["reason"]!="potentially_feasible":break
        actions=[]
        for task in gate["tasks"]:
            aff=np.flatnonzero(task["durations"]+oracle.setup<=budget-s.cost+1e-11)
            for j in aff:
                idx=int(task["indices"][j]);dur=float(task["durations"][j]);deficit=float((s.family.prediction[idx,0]-s.lower[idx])/s.family.scale[idx,0]);actions.append((idx,dur,deficit,task["key"]))
        if not actions:break
        if policy=="cheapest_first":a=min(actions,key=lambda x:(x[1],x[0]))
        elif policy=="shortest_effort":a=min(actions,key=lambda x:(x[1]+oracle.setup,x[0]))
        elif policy=="largest_deficit":a=max(actions,key=lambda x:(x[2],-x[1],-x[0]))
        elif policy=="myopic_voi":a=max(actions,key=lambda x:(x[2]/max(x[1]+oracle.setup,1e-9),-x[1],-x[0]))
        else:a=actions[int(rng.integers(len(actions)))]
        if first is None:first=int(a[0])
        idx,dur,_,key=a;spent=oracle.observe(idx,dur,budget);q=family_quantiles(s.family,s.lower,ALPHA,"max");bounds=lower_bounds(test_prediction,test_scale,q);trace.append({"query":s.queries,"index":idx,"planned_duration":dur,"actual_cost":spent,"cumulative_cost":s.cost,"selected_target_model":key,"selector_seconds":0.,"quantiles":q.tolist(),"best_lower":float(bounds.max())})
    q=family_quantiles(s.family,s.lower,ALPHA,"max");bounds=lower_bounds(test_prediction,test_scale,q);att=bool(bounds.max()>=horizon-1e-10)
    return {"cost":s.cost,"queries":s.queries,"success":int(att),"stop_reason":gate["reason"],"first_hit_cost":s.cost if att else None,"restricted_cost":s.cost if att else budget,"lower_bounds":bounds.tolist(),"best_lower":float(bounds.max()),"selected_model":int(np.argmax(bounds)),"quantiles":q.tolist(),"selector_seconds":0.,"policy_seconds":0.,"initial_lower":initial,"first_action":first},trace
def run_experiment(output_dir,seeds=None):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);system=build_clock_system();seeds=tuple(seeds or SEED_POOLS["confirmation"]);t0=perf_counter();rows=[];checks={k:0 for k in ("score_dominance","quantile_dominance","budget","first_hit","replay","coverage_inclusion","monotone_bounds","horizon_equivalence")};chosen={};diagnostics=[]
    for cond in ("id","future_load_shift"):
        fitp=[];fitl=[];calp=[];call=[];devp=[];devl=[]
        for s in SEED_POOLS["training"]:
            o,t=generate_data(100,160_000_000+s*100+(cond!="id"),"nonlinear_clock",cond);fitp.append(_predict(o,system));fitl.append(t.rul)
        fitp=np.vstack(fitp);fitl=np.concatenate(fitl);scales=np.maximum(.1,np.sqrt(np.mean((fitp-fitl[:,None])**2,0)))
        for s in SEED_POOLS["development"]:
            o,t=generate_data(100,160_500_000+s*100+(cond!="id"),"nonlinear_clock",cond);calp.append(_predict(o,system));call.append(t.rul)
            o,t=generate_data(100,160_700_000+s*100+(cond!="id"),"nonlinear_clock",cond);devp.append(_predict(o,system));devl.append(t.rul)
        pick,_=_choose_single(np.vstack(calp),np.concatenate(call),np.vstack(devp),np.concatenate(devl),scales);chosen[cond]={"id":pick["id"],"scale":float(scales[pick["id"]])}
    for seed in seeds:
      diagnostics.append({"data_seed":seed,**_exact_diagnostic(seed,5000)})
      for ci,(condition,(cal_cond,test_cond)) in enumerate(CONDITIONS.items()):
        info=chosen[cal_cond];idx=info["id"];scale=info["scale"]
        for cohort in range(COHORTS):
            data=161_000_000+seed*10000+ci*1000+cohort*2;cal,ct=generate_data(39,data,"nonlinear_clock",cal_cond);test,tt=generate_data(1,data+1,"nonlinear_clock",test_cond);cp=_predict(cal,system)[:,idx];tp=float(_predict(test,system)[0,idx]);follow=np.maximum(0,cp*np.random.default_rng(data+333).uniform(.45,.85,len(cp)));plan="v11:"+hashlib.sha256(cal.future_load.tobytes()+test.future_load.tobytes()).hexdigest()
            for budget in BUDGETS:
              first_actions={}
              for policy in POLICIES:
                fam=FrozenFamily(cp[:,None],np.full((len(cp),1),scale),(NAMES[idx],),plan);oracle=PassiveFamilyOracle(fam,ct.rul,follow,SETUP)
                if policy=="rank_cost":
                    res,trace=run_acquisition(oracle,np.array([tp]),np.array([scale]),budget,HORIZON,mode="max",policy="rank_cost",seed=data+777,alpha=ALPHA);res["first_action"]=int(trace[0]["index"]) if trace else None
                else:res,trace=_custom(oracle,np.array([tp]),np.array([scale]),budget,HORIZON,policy,seed=data)
                initial=res.pop("initial_lower");audit,_,fullb=audit_path(fam,ct.rul,float(tt.rul[0]),initial,trace,oracle.state,np.array([tp]),np.array([scale]),budget,HORIZON,"max",ALPHA,SETUP)
                for k,v in audit.items():
                    if k in checks:checks[k]+=v
                bounds=res.pop("lower_bounds");res.pop("quantiles");first_actions[policy]=res.get("first_action")
                rows.append({"data_seed":seed,"condition":condition,"cohort":cohort,"budget":budget,"policy":policy,"success":res["success"],"total_cost":res["restricted_cost"]+float(MODEL_COST[idx]),"best_lower":res["best_lower"],"queries":res["queries"],"covered":int(np.max(bounds)<=tt.rul[0]+1e-9),"full_information_target_rate":int(np.max(fullb)>=HORIZON-1e-9),"first_action":res.get("first_action")})
    if any(checks.values()):raise AssertionError(checks)
    summary=aggregate(rows,["condition","budget","policy"],["success","total_cost","best_lower","queries","covered","full_information_target_rate"])
    comparisons=[]
    for condition in CONDITIONS:
      for budget in BUDGETS:
        sub=[r for r in rows if r["condition"]==condition and r["budget"]==budget];base={(r["data_seed"],r["cohort"]):r for r in sub if r["policy"]=="cheapest_first"}
        for pol in POLICIES:
            if pol=="cheapest_first":continue
            z={(r["data_seed"],r["cohort"]):r for r in sub if r["policy"]==pol};d=[z[k]["success"]-base[k]["success"] for k in base];dc=[z[k]["total_cost"]-base[k]["total_cost"] for k in base]
            comparisons.append({"condition":condition,"budget":budget,"policy":pol,"success_difference":float(np.mean(d)),"success_ci95":paired_ci(d),"cost_difference":float(np.mean(dc)),"same_first_action":float(np.mean([z[k]["first_action"]==base[k]["first_action"] for k in base]))})
    csv_write(out/"cohort_trials.csv",rows);csv_write(out/"comparisons.csv",comparisons);dump_json(out/"exact_policy_diagnostic.json",diagnostics)
    result={"experiment":7,"name":"uq_policy_scaling","summary":summary,"comparisons":comparisons,"exact_policy_diagnostic":diagnostics,"checks":checks,"elapsed_seconds":perf_counter()-t0,"limitations":["Synthetic passive follow-up.","Exact/distilled diagnostic is a separate finite latent-state study, not the cohort policy.","Policies use a frozen best-single predictor and matched calibration/test unless stated."]}
    dump_json(out/"summary.json",result);return result
