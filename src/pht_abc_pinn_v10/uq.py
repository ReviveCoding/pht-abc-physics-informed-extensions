"""v10 UQ observation-policy standard baselines on the frozen best-single family."""
from __future__ import annotations
from pathlib import Path
from time import perf_counter
import hashlib
import numpy as np
from pht_abc_pinn_v2.pht import generate_data
from pht_abc_pinn_v3.uq import FrozenFamily,PassiveFamilyOracle,run_acquisition,audit_path,threshold_tasks,feasibility_tasks,family_quantiles,lower_bounds
from pht_abc_pinn_v8.pht import build_system
from pht_abc_pinn_v9.uq import _predict,_choose_single,ALPHA,HORIZON,SETUP,NAMES,MODEL_COST
from pht_abc_pinn_v10.common import SEED_POOLS,csv_write,dump_json,aggregate
BUDGETS=(10.,40.);COHORTS=8
CONDITIONS={"matched_id":("id","id"),"matched_shift":("future_load_shift","future_load_shift"),"mismatched_shift":("id","future_load_shift")}
POLICIES=("random","cheapest_first","largest_deficit","shortest_effort","rank_cost")
def _custom(oracle,test_prediction,test_scale,budget,horizon,policy,seed=0):
    s=oracle.state;tasks=threshold_tasks(s.family,test_prediction,test_scale,horizon,ALPHA,"max");initial=s.lower.copy();trace=[];rng=np.random.default_rng(seed);started=perf_counter()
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
        else:a=actions[int(rng.integers(len(actions)))]
        idx,dur,_,key=a;spent=oracle.observe(idx,dur,budget);q=family_quantiles(s.family,s.lower,ALPHA,"max");bounds=lower_bounds(test_prediction,test_scale,q);trace.append({"query":s.queries,"index":idx,"planned_duration":dur,"actual_cost":spent,"cumulative_cost":s.cost,"selected_target_model":key,"selector_seconds":0.,"quantiles":q.tolist(),"best_lower":float(bounds.max())})
    q=family_quantiles(s.family,s.lower,ALPHA,"max");bounds=lower_bounds(test_prediction,test_scale,q);att=bool(bounds.max()>=horizon-1e-10);return {"cost":s.cost,"queries":s.queries,"success":int(att),"stop_reason":gate["reason"],"first_hit_cost":s.cost if att else None,"restricted_cost":s.cost if att else budget,"lower_bounds":bounds.tolist(),"best_lower":float(bounds.max()),"selected_model":int(np.argmax(bounds)),"quantiles":q.tolist(),"selector_seconds":0.,"policy_seconds":perf_counter()-started,"initial_lower":initial},trace
def run_experiment(output_dir,seeds=None):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);system=build_system();seeds=tuple(seeds or SEED_POOLS["confirmation"]);t0=perf_counter();rows=[];selection=[];checks={k:0 for k in ("score_dominance","quantile_dominance","budget","first_hit","replay","coverage_inclusion","monotone_bounds","horizon_equivalence")};chosen={}
    for cond in ("id","future_load_shift"):
        fitp=[];fitl=[];calp=[];call=[];devp=[];devl=[]
        for s in SEED_POOLS["training"]:o,t=generate_data(100,133_000_000+s*100+(cond!="id"),"nonlinear_clock",cond);fitp.append(_predict(o,system));fitl.append(t.rul)
        fitp=np.vstack(fitp);fitl=np.concatenate(fitl);scales=np.maximum(.1,np.sqrt(np.mean((fitp-fitl[:,None])**2,0)))
        for s in SEED_POOLS["development"]:
            o,t=generate_data(100,133_500_000+s*100+(cond!="id"),"nonlinear_clock",cond);calp.append(_predict(o,system));call.append(t.rul);o,t=generate_data(100,133_700_000+s*100+(cond!="id"),"nonlinear_clock",cond);devp.append(_predict(o,system));devl.append(t.rul)
        pick,grid=_choose_single(np.vstack(calp),np.concatenate(call),np.vstack(devp),np.concatenate(devl),scales);chosen[cond]={"id":pick["id"],"scale":float(scales[pick["id"]])};selection.append({"condition":cond,"selected":pick,"grid":grid,"scales":scales.tolist()})
    for seed in seeds:
        for ci,(condition,(cal_cond,test_cond)) in enumerate(CONDITIONS.items()):
            info=chosen[cal_cond];idx=info["id"];scale=info["scale"]
            for cohort in range(COHORTS):
                data=134_000_000+seed*10000+ci*1000+cohort*2;cal,ct=generate_data(39,data,"nonlinear_clock",cal_cond);test,tt=generate_data(1,data+1,"nonlinear_clock",test_cond);cp=_predict(cal,system)[:,idx];tp=float(_predict(test,system)[0,idx]);follow=np.maximum(0,cp*np.random.default_rng(data+333).uniform(.45,.85,len(cp)));plan="v10:"+hashlib.sha256(cal.future_load.tobytes()+test.future_load.tobytes()).hexdigest()
                for budget in BUDGETS:
                    for policy in POLICIES:
                        fam=FrozenFamily(cp[:,None],np.full((len(cp),1),scale),(NAMES[idx],),plan);oracle=PassiveFamilyOracle(fam,ct.rul,follow,SETUP)
                        if policy in ("random","rank_cost"):res,trace=run_acquisition(oracle,np.array([tp]),np.array([scale]),budget,HORIZON,mode="max",policy=policy,seed=data+777,alpha=ALPHA)
                        else:res,trace=_custom(oracle,np.array([tp]),np.array([scale]),budget,HORIZON,policy,seed=data)
                        initial=res.pop("initial_lower");audit,qfull,fullb=audit_path(fam,ct.rul,float(tt.rul[0]),initial,trace,oracle.state,np.array([tp]),np.array([scale]),budget,HORIZON,"max",ALPHA,SETUP)
                        for k,v in audit.items():
                            if k in checks:checks[k]+=v
                        bounds=res.pop("lower_bounds");res.pop("quantiles");rows.append({"data_seed":seed,"condition":condition,"cohort":cohort,"budget":budget,"policy":policy,"success":res["success"],"total_cost":res["restricted_cost"]+float(MODEL_COST[idx]),"best_lower":res["best_lower"],"queries":res["queries"],"covered":int(np.max(bounds)<=tt.rul[0]+1e-9),"full_information_target_rate":int(np.max(fullb)>=HORIZON-1e-9)})
    if any(checks.values()):raise AssertionError(checks)
    csv_write(out/"cohort_trials.csv",rows);dump_json(out/"model_selection.json",selection);result={"module":"uq_v10","summary":aggregate(rows,["condition","budget","policy"],["success","total_cost","best_lower","queries","covered","full_information_target_rate"]),"selection":selection,"checks":checks,"elapsed_seconds":perf_counter()-t0,"limitations":["Synthetic passive follow-up with the frozen best-single predictor.","Standard policies share the same feasibility and budget contracts.","Coverage claims require matched calibration and test conditions."]};dump_json(out/"summary.json",result);return result
