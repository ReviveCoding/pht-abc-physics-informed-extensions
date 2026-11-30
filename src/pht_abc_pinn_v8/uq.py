"""v8 UQ: final PHT family, rescue-bounded family selection and ceiling-directed acquisition."""
from __future__ import annotations
from pathlib import Path
from time import perf_counter
import hashlib,itertools,json
import numpy as np
from pht_abc_pinn.uq import upper_quantile,wilson_interval
from pht_abc_pinn_v2.pht import generate_data
from pht_abc_pinn_v3.uq import FrozenFamily,PassiveFamilyOracle,run_acquisition,audit_path
from pht_abc_pinn_v7.uq import _exact_policy_diagnostic
from pht_abc_pinn_v8.pht import build_system
from pht_abc_pinn_v8.common import SEED_POOLS,csv_write,dump_json

ALPHA=.1;HORIZON=10.;BUDGETS=(0.,10.,40.);SETUP=.02;COHORTS=20
CONDITIONS={"matched_id":("id","id"),"matched_shift":("future_load_shift","future_load_shift"),"mismatched_shift":("id","future_load_shift")}
NAMES=("physical","selector","mixed")
MODEL_COST=np.array([1.0,1.25,.35])


def _predict(obs,system):
    t=perf_counter();sel,_,pred,_,_=system.select(obs);secs=perf_counter()-t
    return np.column_stack((pred[:,0],sel,pred[:,3])),secs

def _eval_family(cal_pred,cal_life,test_pred,test_life,scales,ids):
    ids=np.asarray(ids,int);score=np.max((cal_pred[:,ids]-cal_life[:,None])/scales[None,ids],axis=1);q=upper_quantile(score,ALPHA);lower=np.maximum(0,test_pred[:,ids]-scales[ids]*q);best=lower.max(axis=1)
    return {"ids":ids.tolist(),"q":float(q),"lower":best,"success":float(np.mean(best>=HORIZON)),"coverage":float(np.mean(test_life>=best)),"mean_lower":float(np.mean(best)),"cost":float(MODEL_COST[ids].sum())}

def _select_family(cal_pred,cal_life,dev_pred,dev_life,scales):
    cands=[]
    for r in range(1,4):
        for ids in itertools.combinations(range(3),r):
            c=_eval_family(cal_pred,cal_life,dev_pred,dev_life,scales,ids);cands.append(c)
    singles=[c for c in cands if len(c["ids"])==1];base=max(singles,key=lambda x:(x["success"],x["mean_lower"],-x["cost"]))
    n=len(dev_life)
    for c in cands:
        rescue=(base["lower"]<HORIZON)&(c["lower"]>=HORIZON);harm=(base["lower"]>=HORIZON)&(c["lower"]<HORIZON)
        rlo,_=wilson_interval(int(rescue.sum()),n,level_z=1.6448536269514722);_,hhi=wilson_interval(int(harm.sum()),n,level_z=1.6448536269514722)
        utility=float(rlo-hhi-.01*max(0,c["q"]-base["q"])-.004*max(0,c["cost"]-base["cost"]))
        c.update(rescue=float(rescue.mean()),harm=float(harm.mean()),rescue_lcb=float(rlo),harm_ucb=float(hhi),utility=utility)
    positive=[c for c in cands if c["utility"]>0 and c["coverage"]>=.88]
    selected=max(positive,key=lambda x:(x["utility"],x["success"],x["mean_lower"],-x["cost"])) if positive else base
    return selected,base,cands

def _summary(rows):
    out=[]
    keys=sorted({(r["condition"],r["family"],r["budget"],r["policy"]) for r in rows})
    for key in keys:
        s=[r for r in rows if (r["condition"],r["family"],r["budget"],r["policy"])==key];n=len(s)
        out.append({"condition":key[0],"family":key[1],"budget":key[2],"policy":key[3],"cohorts":n,"success_rate":float(np.mean([r["success"] for r in s])),"coverage":float(np.mean([r["covered"] for r in s])),"mean_best_lower":float(np.mean([r["best_lower"] for r in s])),"mean_restricted_cost":float(np.mean([r["restricted_cost"] for r in s])),"mean_total_cost":float(np.mean([r["total_cost"] for r in s])),"full_information_target_rate":float(np.mean([r["full_target_attainable"] for r in s])),"ceiling_gap":float(np.mean([r["full_target_attainable"]-r["success"] for r in s]))})
    return out


def run_experiment(output_dir,seeds=None):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);system=build_system();seeds=tuple(seeds or SEED_POOLS["final_confirmation"]);start=perf_counter();rows=[];selections=[];checks={k:0 for k in ("score_dominance","quantile_dominance","budget","first_hit","replay","coverage_inclusion","monotone_bounds","horizon_equivalence")};diagnostics=[]
    selected_by_condition={}
    # Independent scale fit.
    for cal_cond in ("id","future_load_shift"):
        sf=[];sl=[]
        for s in SEED_POOLS["base_training"]:
            o,t=generate_data(120,60_000_000+s*100+(0 if cal_cond=="id" else 1),"nonlinear_clock",cal_cond);p,_=_predict(o,system);sf.append(p);sl.append(t.rul)
        sf=np.vstack(sf);sl=np.concatenate(sl);scales=np.maximum(.1,np.sqrt(np.mean((sf-sl[:,None])**2,axis=0)))
        # Development family selection with separate calibration and evaluation data.
        cp=[];cl=[];dp=[];dl=[]
        for s in SEED_POOLS["selector_development"]:
            o,t=generate_data(80,61_000_000+s*100+(0 if cal_cond=="id" else 1),"nonlinear_clock",cal_cond);p,_=_predict(o,system);cp.append(p);cl.append(t.rul)
            o,t=generate_data(80,62_000_000+s*100+(0 if cal_cond=="id" else 1),"nonlinear_clock",cal_cond);p,_=_predict(o,system);dp.append(p);dl.append(t.rul)
        selected,base,cands=_select_family(np.vstack(cp),np.concatenate(cl),np.vstack(dp),np.concatenate(dl),scales)
        selected_by_condition[cal_cond]={"selected":selected,"best_single":base,"candidates":cands,"scales":scales}
        selections.append({"calibration_condition":cal_cond,"selected":{k:v for k,v in selected.items() if k!="lower"},"best_single":{k:v for k,v in base.items() if k!="lower"},"candidates":[{k:v for k,v in c.items() if k!="lower"} for c in cands],"scales":scales.tolist()})
    for seed in seeds:
        diagnostics.append({"data_seed":seed,**_exact_policy_diagnostic(seed,n=400)})
        for ci,(condition,(cal_cond,test_cond)) in enumerate(CONDITIONS.items()):
            info=selected_by_condition[cal_cond];fam_defs={"best_single":info["best_single"]["ids"],"selected_family":info["selected"]["ids"],"all3":[0,1,2]}
            for cohort in range(COHORTS):
                data=63_000_000+seed*10000+ci*1000+cohort*2;cal,ct=generate_data(39,data,"nonlinear_clock",cal_cond);test,tt=generate_data(1,data+1,"nonlinear_clock",test_cond);cp,csec=_predict(cal,system);tp,tsec=_predict(test,system);tp=tp[0]
                fraction=np.random.default_rng(data+999).uniform(.45,.85,len(cp));follow=np.maximum(0,cp[:,1]*fraction);plan="v8:"+hashlib.sha256(cal.future_load.tobytes()+test.future_load.tobytes()).hexdigest()
                for name,ids0 in fam_defs.items():
                    ids=np.asarray(ids0,int);inf_cost=float(MODEL_COST[ids].sum())
                    for budget in BUDGETS:
                        for policy in ("rank_cost","random"):
                            family=FrozenFamily(cp[:,ids],np.tile(info["scales"][ids],(len(cp),1)),tuple(NAMES[i] for i in ids),plan);oracle=PassiveFamilyOracle(family,ct.rul,follow,SETUP);result,trace=run_acquisition(oracle,tp[ids],info["scales"][ids],budget,HORIZON,mode="max",policy=policy,seed=data+8000,alpha=ALPHA)
                            initial=result.pop("initial_lower");audit,qfull,fullbounds=audit_path(family,ct.rul,float(tt.rul[0]),initial,trace,oracle.state,tp[ids],info["scales"][ids],budget,HORIZON,"max",ALPHA,SETUP)
                            for k,v in audit.items():
                                if k in checks:checks[k]+=v
                            bounds=result.pop("lower_bounds");result.pop("quantiles")
                            rows.append({"data_seed":seed,"condition":condition,"cohort":cohort,"family":name,"family_ids":json.dumps(ids.tolist()),"budget":budget,"policy":policy,"success":result["success"],"restricted_cost":result["restricted_cost"],"model_inference_cost":inf_cost,"total_cost":result["restricted_cost"]+inf_cost,"best_lower":result["best_lower"],"queries":result["queries"],"covered":int(np.max(bounds)<=tt.rul[0]+1e-9),"full_target_attainable":int(np.max(fullbounds)>=HORIZON-1e-9),"full_best_lower":float(np.max(fullbounds))})
    if any(checks.values()):raise AssertionError(checks)
    csv_write(out/"cohort_trials.csv",rows);dump_json(out/"family_selection.json",selections);dump_json(out/"exact_policy_diagnostic.json",diagnostics)
    result={"module":"uq_v8","config":{"horizon":HORIZON,"budgets":list(BUDGETS),"cohorts_per_seed":COHORTS},"summary":_summary(rows),"selections":selections,"exact_policy_diagnostic":diagnostics,"checks":checks,"elapsed_seconds":perf_counter()-start,"limitations":["Synthetic passive follow-up with frozen predictors and plan.","Family rescue is selected on finite development cohorts and recalibrated before final evaluation.","Exact-policy diagnostic is a separate small two-state mechanism, not the full cohort generator."]}
    dump_json(out/"summary.json",result);return result
