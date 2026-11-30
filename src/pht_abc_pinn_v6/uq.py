"""UQ v6: hard dominance pruning and lower-tail rescue family selection."""
from __future__ import annotations

import csv,hashlib,itertools,json
from pathlib import Path
from time import perf_counter
import numpy as np

from pht_abc_pinn.nn import MLP
from pht_abc_pinn.uq import upper_quantile
from pht_abc_pinn_v2.pht import NeuralClock,generate_data,nominal_clock,fit_parametric_clock
from pht_abc_pinn_v3.uq import FrozenFamily,PassiveFamilyOracle,run_acquisition,audit_path,_predict_all
from pht_abc_pinn_v4.pht import GuardedClock
from pht_abc_pinn_v5.uq import _choose_subset as choose_corr_subset

ALPHA=.1;HORIZON=10.;BUDGETS=(0.,10.,40.);SETUP=.02;COHORTS=30
CONDITIONS={"matched_id":("id","id"),"matched_shift":("future_load_shift","future_load_shift"),"mismatched_shift":("id","future_load_shift")}
NAMES=("nominal","parametric","neural","guarded")


def _csv(path,rows):
    if not rows:return
    with Path(path).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def _family_eval(pred_cal,life_cal,pred_test,life_test,scales,ids,costs):
    ids=np.asarray(ids,int);q=upper_quantile(np.max((pred_cal[:,ids]-life_cal[:,None])/scales[None,ids],axis=1),ALPHA)
    lower=np.maximum(0,pred_test[:,ids]-scales[None,ids]*q).max(axis=1)
    return {"ids":ids.tolist(),"q":float(q),"lower":lower,"success":float(np.mean(lower>=HORIZON)),"coverage":float(np.mean(life_test>=lower)),"mean_lower":float(lower.mean()),"inference_cost":float(costs[ids].sum())}


def _choose_rescue_subset(pred_cal,life_cal,pred_test,life_test,scales,costs):
    singles=[_family_eval(pred_cal,life_cal,pred_test,life_test,scales,[i],costs) for i in range(pred_cal.shape[1])]
    base=max(singles,key=lambda c:(c["success"],c["mean_lower"],-c["inference_cost"]))
    candidates=[]
    for r in range(1,pred_cal.shape[1]+1):
        for ids in itertools.combinations(range(pred_cal.shape[1]),r):
            c=_family_eval(pred_cal,life_cal,pred_test,life_test,scales,ids,costs)
            rescue=float(np.mean((base["lower"]<HORIZON)&(c["lower"]>=HORIZON)))
            harm=float(np.mean((base["lower"]>=HORIZON)&(c["lower"]<HORIZON)))
            c.update(rescue=rescue,harm=harm,quantile_penalty=max(0.,c["q"]-base["q"]))
            candidates.append(c)
    feasible=[c for c in candidates if c["coverage"]>=.88]
    selected=max(feasible or candidates,key=lambda c:(c["success"],c["rescue"]-c["harm"],c["mean_lower"],-c["inference_cost"],-len(c["ids"])))
    return selected,candidates,base


def _summarize(rows):
    out=[]
    for g in sorted({(r["condition"],r["family"],r["budget"],r["policy"]) for r in rows}):
        s=[r for r in rows if (r["condition"],r["family"],r["budget"],r["policy"])==g]
        out.append({"condition":g[0],"family":g[1],"budget":g[2],"policy":g[3],"cohorts":len(s),"success_count":sum(r["success"] for r in s),"success_rate":float(np.mean([r["success"] for r in s])),"coverage":float(np.mean([r["covered"] for r in s])),"mean_cost":float(np.mean([r["cost"] for r in s])),"mean_restricted_cost":float(np.mean([r["restricted_cost"] for r in s])),"mean_best_lower":float(np.mean([r["best_lower"] for r in s])),"full_target_rate":float(np.mean([r["full_target_attainable"] for r in s]))})
    return out


def run_experiment(output_dir,seeds):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);root=Path(__file__).resolve().parents[1]
    rows=[];selections=[];checks={k:0 for k in ["score_dominance","quantile_dominance","budget","first_hit","replay","coverage_inclusion","monotone_bounds","horizon_equivalence"]};start=perf_counter()
    for seed in seeds:
        ck=root/"results/v2/pht/models"/f"clock_{seed}_nonlinear_clock_11.npz";neural=NeuralClock(11);neural.net=MLP.load(ck)
        train,_=generate_data(320,seed*1000+101,"nonlinear_clock","id");parametric,_=fit_parametric_clock(train);low,high=float(train.loads.min()),float(train.loads.max());guarded=GuardedClock(parametric,neural,low,high)
        clocks=[nominal_clock,parametric,neural,guarded];costs=np.array([1.,1.2,3.,3.2]);base=170_000_000+seed*10_000
        scale_obs,scale_truth=generate_data(240,base,"nonlinear_clock","id");scale_pred,_=_predict_all(scale_obs,clocks);scale_pred=scale_pred[:,:4];scales=np.maximum(.1,np.sqrt(np.mean((scale_pred-scale_truth.rul[:,None])**2,axis=0)))
        selected={}
        for cond in ("id","future_load_shift"):
            cal,ct=generate_data(199,base+10+(0 if cond=="id" else 2),"nonlinear_clock",cond);test,tt=generate_data(160,base+11+(0 if cond=="id" else 2),"nonlinear_clock",cond)
            pc,_=_predict_all(cal,clocks);pt,_=_predict_all(test,clocks);pc=pc[:,:4];pt=pt[:,:4]
            corr,cgrid=choose_corr_subset(pc,ct.rul,pt,tt.rul,scales,costs)
            rescue,rgrid,best_single=_choose_rescue_subset(pc,ct.rul,pt,tt.rul,scales,costs)
            selected[cond]={"correlation":corr["ids"],"rescue":rescue["ids"],"best_single":best_single["ids"]}
            selections.append({"data_seed":int(seed),"calibration_condition":cond,"correlation_selected":corr,"rescue_selected":{k:v for k,v in rescue.items() if k!="lower"},"best_single":{k:v for k,v in best_single.items() if k!="lower"},"rescue_candidates":[{k:v for k,v in x.items() if k!="lower"} for x in rgrid]})
        for ci,(condition,(cal_cond,test_cond)) in enumerate(CONDITIONS.items()):
            fam={"neural_single":[2],"all4":[0,1,2,3],"correlation_selected":selected[cal_cond]["correlation"],"rescue_selected":selected[cal_cond]["rescue"],"best_single":selected[cal_cond]["best_single"]}
            for cohort in range(COHORTS):
                data=base+1000+ci*1000+2*cohort;cal,ct=generate_data(39,data,"nonlinear_clock",cal_cond);test,tt=generate_data(1,data+1,"nonlinear_clock",test_cond)
                cf,_=_predict_all(cal,clocks);tf,_=_predict_all(test,clocks);cf=cf[:,:4];tf=tf[0,:4]
                fraction=np.random.default_rng(data+5000).uniform(.45,.85,len(cf));follow=np.maximum(0,cf[:,2]*fraction);plan="v6:"+hashlib.sha256(cal.future_load.tobytes()+test.future_load.tobytes()).hexdigest()
                for name,ids0 in fam.items():
                    ids=np.asarray(ids0,int)
                    for budget in BUDGETS:
                        for policy in ("rank_cost","random"):
                            family=FrozenFamily(cf[:,ids],np.tile(scales[ids],(len(cf),1)),tuple(NAMES[i] for i in ids),plan);oracle=PassiveFamilyOracle(family,ct.rul,follow,SETUP)
                            result,trace=run_acquisition(oracle,tf[ids],scales[ids],budget,HORIZON,mode="max",policy=policy,seed=data+9000,alpha=ALPHA)
                            initial=result.pop("initial_lower");audit,qfull,fullbounds=audit_path(family,ct.rul,float(tt.rul[0]),initial,trace,oracle.state,tf[ids],scales[ids],budget,HORIZON,"max",ALPHA,SETUP)
                            for k,v in audit.items():
                                if k in checks:checks[k]+=v
                            bounds=result.pop("lower_bounds");result.pop("quantiles")
                            rows.append({"data_seed":int(seed),"condition":condition,"cohort":cohort,"family":name,"family_ids":json.dumps(ids.tolist()),"budget":budget,"policy":policy,"success":result["success"],"cost":result["cost"],"restricted_cost":result["restricted_cost"],"best_lower":result["best_lower"],"queries":result["queries"],"covered":int(np.max(bounds)<=tt.rul[0]+1e-9),"full_target_attainable":int(np.max(fullbounds)>=HORIZON-1e-9),"full_best_lower":float(np.max(fullbounds))})
    if any(checks.values()):raise AssertionError(checks)
    _csv(out/"cohort_trials.csv",rows);(out/"family_selection.json").write_text(json.dumps(selections,indent=2,allow_nan=False))
    result={"module":"uq_v6","config":{"seeds":list(map(int,seeds)),"models":list(NAMES),"horizon":HORIZON,"budgets":list(BUDGETS)},"summary":_summarize(rows),"selections":selections,"checks":checks,"elapsed_seconds":perf_counter()-start,"limitations":["Synthetic passive follow-up with fixed predictors and plan.","Lower-tail rescue is selected on independent development cohorts and requires fresh calibration.","Mismatched calibration/test coverage is descriptive only."]}
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False));return result
