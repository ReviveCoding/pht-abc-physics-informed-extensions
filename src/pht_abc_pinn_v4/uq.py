"""UQ v4: development-selected model subsets for passive lifetime calibration."""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from pht_abc_pinn.nn import MLP
from pht_abc_pinn.uq import upper_quantile
from pht_abc_pinn_v2.pht import NeuralClock, generate_data, nominal_clock, fit_parametric_clock
from pht_abc_pinn_v3.uq import (
    FrozenFamily, PassiveFamilyOracle, run_acquisition, audit_path, _predict_all,
)

ALPHA=.1; HORIZON=10.; BUDGETS=(0.,10.,40.); SETUP=.02; COHORTS=30
CONDITIONS={"matched_id":("id","id"),"matched_shift":("future_load_shift","future_load_shift"),
            "mismatched_shift":("id","future_load_shift")}


def _csv(path,rows):
    if not rows:return
    with Path(path).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def _choose_subset(pred_cal, life_cal, pred_test, life_test, scales):
    candidates=[]
    for r in range(1,4):
        for ids in itertools.combinations(range(3),r):
            ids=np.asarray(ids,int)
            q=upper_quantile(np.max((pred_cal[:,ids]-life_cal[:,None])/scales[None,ids],axis=1),ALPHA)
            lower=np.maximum(0,pred_test[:,ids]-scales[None,ids]*q).max(axis=1)
            success=float(np.mean(lower>=HORIZON));coverage=float(np.mean(life_test>=lower))
            candidates.append({"ids":ids.tolist(),"success":success,"coverage":coverage,"mean_lower":float(lower.mean()),"q":float(q)})
    # Coverage guard is development-only; if no subset reaches it, select by success then coverage.
    feasible=[c for c in candidates if c["coverage"]>=.88]
    selected=max(feasible or candidates,key=lambda c:(c["success"],c["mean_lower"],-len(c["ids"]),c["coverage"]))
    return selected,candidates


def _summarize(rows):
    out=[]
    for group in sorted({(r["condition"],r["family"],r["budget"],r["policy"]) for r in rows}):
        s=[r for r in rows if (r["condition"],r["family"],r["budget"],r["policy"])==group]
        out.append({"condition":group[0],"family":group[1],"budget":group[2],"policy":group[3],"cohorts":len(s),
                    "success_count":sum(r["success"] for r in s),"success_rate":float(np.mean([r["success"] for r in s])),
                    "coverage":float(np.mean([r["covered"] for r in s])),"mean_cost":float(np.mean([r["cost"] for r in s])),
                    "mean_restricted_cost":float(np.mean([r["restricted_cost"] for r in s])),
                    "mean_best_lower":float(np.mean([r["best_lower"] for r in s])),
                    "full_target_rate":float(np.mean([r["full_target_attainable"] for r in s]))})
    return out


def run_experiment(output_dir,seeds):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);root=Path(__file__).resolve().parents[1]
    rows=[];selections=[];checks={k:0 for k in ["score_dominance","quantile_dominance","budget","first_hit","replay","coverage_inclusion","monotone_bounds","horizon_equivalence"]};started=perf_counter()
    for seed in seeds:
        checkpoint=root/"results/v2/pht/models"/f"clock_{seed}_nonlinear_clock_11.npz"
        neural=NeuralClock(11);neural.net=MLP.load(checkpoint)
        train,_=generate_data(320,int(seed)*1000+101,"nonlinear_clock","id")
        parametric,param_info=fit_parametric_clock(train);clocks=[nominal_clock,parametric,neural]
        base=61_000_000+int(seed)*10_000
        scale_obs,scale_truth=generate_data(240,base,"nonlinear_clock","id")
        scale_pred,_=_predict_all(scale_obs,clocks);scales=np.maximum(.1,np.sqrt(np.mean((scale_pred[:,:3]-scale_truth.rul[:,None])**2,axis=0)))
        selections_seed={}
        for cal_condition in ("id","future_load_shift"):
            dcal,dcal_truth=generate_data(199,base+10+(0 if cal_condition=="id" else 2),"nonlinear_clock",cal_condition)
            dtest,dtest_truth=generate_data(160,base+11+(0 if cal_condition=="id" else 2),"nonlinear_clock",cal_condition)
            pcal,_=_predict_all(dcal,clocks);ptest,_=_predict_all(dtest,clocks)
            selected,candidates=_choose_subset(pcal[:,:3],dcal_truth.rul,ptest[:,:3],dtest_truth.rul,scales)
            selections_seed[cal_condition]=selected["ids"]
            selections.append({"data_seed":int(seed),"calibration_condition":cal_condition,"selected":selected,"candidates":candidates})
        # Development-selected single remains a strong control.
        dev_obs,dev_truth=generate_data(240,base+20,"nonlinear_clock","id");dev_pred,_=_predict_all(dev_obs,clocks)
        single=int(np.argmin(np.sqrt(np.mean((dev_pred[:,:3]-dev_truth.rul[:,None])**2,axis=0))))
        for ci,(condition,(cal_condition,test_condition)) in enumerate(CONDITIONS.items()):
            families={"neural_single":[2],"dev_selected_single":[single],"all3":[0,1,2],
                      "dev_selected_subset":selections_seed[cal_condition]}
            for cohort in range(COHORTS):
                data=base+1000+ci*1000+2*cohort
                cal_obs,cal_truth=generate_data(39,data,"nonlinear_clock",cal_condition)
                test_obs,test_truth=generate_data(1,data+1,"nonlinear_clock",test_condition)
                cf,ctime=_predict_all(cal_obs,clocks);tf,ttime=_predict_all(test_obs,clocks);tf=tf[0]
                fraction=np.random.default_rng(data+5000).uniform(.45,.85,len(cf));follow=np.maximum(0,cf[:,2]*fraction)
                plan="v4:"+hashlib.sha256(cal_obs.future_load.tobytes()+test_obs.future_load.tobytes()).hexdigest()
                for name,ids0 in families.items():
                    ids=np.asarray(ids0,int)
                    for budget in BUDGETS:
                        for policy in ("rank_cost","random"):
                            family=FrozenFamily(cf[:,ids],np.tile(scales[ids],(len(cf),1)),tuple(map(str,ids)),plan)
                            oracle=PassiveFamilyOracle(family,cal_truth.rul,follow,SETUP)
                            result,trace=run_acquisition(oracle,tf[ids],scales[ids],budget,HORIZON,mode="max",policy=policy,seed=data+9000,alpha=ALPHA)
                            initial=result.pop("initial_lower")
                            audit,qfull,fullbounds=audit_path(family,cal_truth.rul,float(test_truth.rul[0]),initial,trace,oracle.state,tf[ids],scales[ids],budget,HORIZON,"max",ALPHA,SETUP)
                            for k,v in audit.items():
                                if k in checks: checks[k]+=v
                            bounds=result.pop("lower_bounds");result.pop("quantiles")
                            rows.append({"data_seed":int(seed),"condition":condition,"cohort":cohort,"family":name,"family_ids":json.dumps(ids.tolist()),
                                         "budget":budget,"policy":policy,"success":result["success"],"cost":result["cost"],"restricted_cost":result["restricted_cost"],
                                         "best_lower":result["best_lower"],"queries":result["queries"],"covered":int(np.max(bounds)<=test_truth.rul[0]+1e-9),
                                         "full_target_attainable":int(np.max(fullbounds)>=HORIZON-1e-9),"full_best_lower":float(np.max(fullbounds)),
                                         "evaluation_only_test_rul":float(test_truth.rul[0])})
    if any(checks.values()):raise AssertionError(checks)
    _csv(out/"cohort_trials.csv",rows);(out/"family_selection.json").write_text(json.dumps(selections,indent=2,allow_nan=False))
    result={"module":"uq_v4","config":{"seeds":list(map(int,seeds)),"cohorts_per_seed_condition":COHORTS,"horizon":HORIZON,"budgets":list(BUDGETS)},
            "summary":_summarize(rows),"selections":selections,"checks":checks,"elapsed_seconds":perf_counter()-started,
            "limitations":["Subset selection uses independent development calibration/test data from the declared target calibration population.",
                           "Mismatched calibration/test results are descriptive and have no conformal coverage claim.",
                           "Family selection optimizes development horizon attainment and does not guarantee dominance on every future cohort."]}
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    return result
