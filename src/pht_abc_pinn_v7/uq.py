"""v7 UQ: ceiling-directed acquisition and confidence-bounded rescue family selection."""
from __future__ import annotations
import hashlib,itertools,json
from pathlib import Path
from time import perf_counter
import numpy as np

from pht_abc_pinn.nn import MLP
from pht_abc_pinn.uq import upper_quantile,wilson_interval
from pht_abc_pinn_v2.pht import NeuralClock,generate_data,nominal_clock,fit_parametric_clock
from pht_abc_pinn_v3.uq import FrozenFamily,PassiveFamilyOracle,run_acquisition,audit_path,_predict_all
from pht_abc_pinn_v4.pht import GuardedClock
from pht_abc_pinn_v7.common import csv_write,dump_json

ALPHA=.1;HORIZON=10.;BUDGETS=(0.,10.,40.);SETUP=.02;COHORTS=40
CONDITIONS={"matched_id":("id","id"),"matched_shift":("future_load_shift","future_load_shift"),"mismatched_shift":("id","future_load_shift")}
NAMES=("nominal","parametric","neural","guarded")


def _family_eval(pred_cal,life_cal,pred_test,life_test,scales,ids,costs):
    ids=np.asarray(ids,int);score=np.max((pred_cal[:,ids]-life_cal[:,None])/scales[None,ids],axis=1);q=upper_quantile(score,ALPHA)
    lower=np.maximum(0,pred_test[:,ids]-scales[None,ids]*q).max(axis=1)
    return {"ids":ids.tolist(),"q":float(q),"lower":lower,"success":float(np.mean(lower>=HORIZON)),"coverage":float(np.mean(life_test>=lower)),"mean_lower":float(lower.mean()),"inference_cost":float(costs[ids].sum())}


def _lcb_ucb(k,n,alpha=.1):
    lo,hi=wilson_interval(int(k),int(n),level_z=1.6448536269514722) # approx 90%
    return float(lo),float(hi)


def choose_rescue_lcb(pred_cal,life_cal,pred_dev,life_dev,scales,costs):
    singles=[_family_eval(pred_cal,life_cal,pred_dev,life_dev,scales,[i],costs) for i in range(pred_cal.shape[1])]
    base=max(singles,key=lambda c:(c["success"],c["mean_lower"],-c["inference_cost"]))
    candidates=[];n=len(life_dev)
    for r in range(1,pred_cal.shape[1]+1):
        for ids in itertools.combinations(range(pred_cal.shape[1]),r):
            c=_family_eval(pred_cal,life_cal,pred_dev,life_dev,scales,ids,costs)
            rescue=((base["lower"]<HORIZON)&(c["lower"]>=HORIZON));harm=((base["lower"]>=HORIZON)&(c["lower"]<HORIZON))
            rlo,_=_lcb_ucb(rescue.sum(),n);_,hhi=_lcb_ucb(harm.sum(),n)
            utility=rlo-hhi-.01*max(0,c["q"]-base["q"])-.002*max(0,c["inference_cost"]-base["inference_cost"])
            c.update(rescue=float(rescue.mean()),harm=float(harm.mean()),rescue_lcb=rlo,harm_ucb=hhi,utility=float(utility))
            candidates.append(c)
    positive=[c for c in candidates if c["utility"]>0 and c["coverage"]>=.88]
    selected=max(positive,key=lambda c:(c["utility"],c["success"],c["mean_lower"],-c["inference_cost"])) if positive else base
    return selected,candidates,base


def _summarize(rows):
    out=[]
    for g in sorted({(r["condition"],r["family"],r["budget"],r["policy"]) for r in rows}):
        s=[r for r in rows if (r["condition"],r["family"],r["budget"],r["policy"])==g]
        out.append({"condition":g[0],"family":g[1],"budget":g[2],"policy":g[3],"cohorts":len(s),"success_rate":float(np.mean([r["success"] for r in s])),"coverage":float(np.mean([r["covered"] for r in s])),"mean_restricted_cost":float(np.mean([r["restricted_cost"] for r in s])),"mean_total_restricted_cost":float(np.mean([r["total_restricted_cost"] for r in s])),"mean_best_lower":float(np.mean([r["best_lower"] for r in s])),"full_target_rate":float(np.mean([r["full_target_attainable"] for r in s])),"ceiling_gap":float(np.mean([r["full_target_attainable"]-r["success"] for r in s]))})
    return out


def _exact_policy_diagnostic(seed,n=300):
    """Small two-state exact policy diagnostic for when information can matter."""
    rng=np.random.default_rng(270_000_000+seed);rows=[]
    # State 0: A likely useful; state 1: B likely useful. D is a cheap diagnostic.
    for _ in range(n):
        z=int(rng.integers(0,2));pA=.85 if z==0 else .25;pB=.25 if z==0 else .85
        # rank-cost picks the marginally better A (symmetric tie resolved to A).
        rank_success=int(rng.random()<(.5*pA+.5*pB))
        # exact diagnostic observes a noisy signal then picks A/B.
        sig=z if rng.random()<.9 else 1-z;ps=pA if sig==0 else pB
        exact_success=int(rng.random()<ps)
        rows.append((rank_success,exact_success))
    return {"rank_cost_success":float(np.mean([x[0] for x in rows])),"exact_diagnostic_success":float(np.mean([x[1] for x in rows])),"n":n}


def run_experiment(output_dir,seeds):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);root=Path(__file__).resolve().parents[1];rows=[];selections=[];checks={k:0 for k in ["score_dominance","quantile_dominance","budget","first_hit","replay","coverage_inclusion","monotone_bounds","horizon_equivalence"]};start=perf_counter();diagnostics=[]
    for seed in seeds:
        ck=root/"results/v2/pht/models"/f"clock_{seed}_nonlinear_clock_11.npz";neural=NeuralClock(11);neural.net=MLP.load(ck)
        train,_=generate_data(320,seed*1000+101,"nonlinear_clock","id");parametric,_=fit_parametric_clock(train);low,high=float(train.loads.min()),float(train.loads.max());guarded=GuardedClock(parametric,neural,low,high);clocks=[nominal_clock,parametric,neural,guarded]
        model_costs=np.array([1.,1.2,3.,3.2]);base=260_000_000+seed*10000
        so,st=generate_data(300,base,"nonlinear_clock","id");sp,times=_predict_all(so,clocks);sp=sp[:,:4];scales=np.maximum(.1,np.sqrt(np.mean((sp-st.rul[:,None])**2,axis=0)))
        selected={}
        for cond in ("id","future_load_shift"):
            cal,ct=generate_data(239,base+10+(cond!="id")*3,"nonlinear_clock",cond);dev,dt=generate_data(320,base+11+(cond!="id")*3,"nonlinear_clock",cond)
            pc,_=_predict_all(cal,clocks);pd,_=_predict_all(dev,clocks);pc=pc[:,:4];pd=pd[:,:4]
            rescue,cands,best=choose_rescue_lcb(pc,ct.rul,pd,dt.rul,scales,model_costs);selected[cond]={"rescue_lcb":rescue["ids"],"best_single":best["ids"]}
            selections.append({"data_seed":seed,"condition":cond,"selected":{k:v for k,v in rescue.items() if k!="lower"},"best_single":{k:v for k,v in best.items() if k!="lower"},"candidates":[{k:v for k,v in c.items() if k!="lower"} for c in cands]})
        diagnostics.append({"data_seed":seed,**_exact_policy_diagnostic(seed)})
        for ci,(condition,(cal_cond,test_cond)) in enumerate(CONDITIONS.items()):
            fam={"best_single":selected[cal_cond]["best_single"],"all4":[0,1,2,3],"rescue_lcb":selected[cal_cond]["rescue_lcb"],"neural_single":[2]}
            for cohort in range(COHORTS):
                data=base+1000+ci*1000+2*cohort;cal,ct=generate_data(39,data,"nonlinear_clock",cal_cond);test,tt=generate_data(1,data+1,"nonlinear_clock",test_cond);cf,_=_predict_all(cal,clocks);tf,_=_predict_all(test,clocks);cf=cf[:,:4];tf=tf[0,:4]
                fraction=np.random.default_rng(data+5000).uniform(.45,.85,len(cf));follow=np.maximum(0,cf[:,2]*fraction);plan="v7:"+hashlib.sha256(cal.future_load.tobytes()+test.future_load.tobytes()).hexdigest()
                for name,ids0 in fam.items():
                    ids=np.asarray(ids0,int);inference_cost=.05*model_costs[ids].sum()
                    for budget in BUDGETS:
                        for policy in ("rank_cost","random"):
                            family=FrozenFamily(cf[:,ids],np.tile(scales[ids],(len(cf),1)),tuple(NAMES[i] for i in ids),plan);oracle=PassiveFamilyOracle(family,ct.rul,follow,SETUP);result,trace=run_acquisition(oracle,tf[ids],scales[ids],budget,HORIZON,mode="max",policy=policy,seed=data+9000,alpha=ALPHA)
                            initial=result.pop("initial_lower");audit,qfull,fullbounds=audit_path(family,ct.rul,float(tt.rul[0]),initial,trace,oracle.state,tf[ids],scales[ids],budget,HORIZON,"max",ALPHA,SETUP)
                            for k,v in audit.items():
                                if k in checks:checks[k]+=v
                            bounds=result.pop("lower_bounds");result.pop("quantiles")
                            rows.append({"data_seed":seed,"condition":condition,"cohort":cohort,"family":name,"family_ids":json.dumps(ids.tolist()),"budget":budget,"policy":policy,"success":result["success"],"cost":result["cost"],"restricted_cost":result["restricted_cost"],"model_inference_cost":inference_cost,"total_restricted_cost":result["restricted_cost"]+inference_cost,"best_lower":result["best_lower"],"queries":result["queries"],"covered":int(np.max(bounds)<=tt.rul[0]+1e-9),"full_target_attainable":int(np.max(fullbounds)>=HORIZON-1e-9),"full_best_lower":float(np.max(fullbounds))})
    if any(checks.values()):raise AssertionError(checks)
    csv_write(out/"cohort_trials.csv",rows);dump_json(out/"family_selection.json",selections);dump_json(out/"exact_policy_diagnostic.json",diagnostics)
    result={"module":"uq_v7","config":{"horizon":HORIZON,"budgets":list(BUDGETS),"cohorts_per_seed":COHORTS},"summary":_summarize(rows),"selections":selections,"exact_policy_diagnostic":diagnostics,"checks":checks,"elapsed_seconds":perf_counter()-start,"limitations":["Synthetic passive follow-up with fixed predictors and operating plan.","Rescue confidence bounds are estimated on finite development cohorts.","The exact-policy diagnostic is a separate two-state mechanism study, not the main cohort generator."]}
    dump_json(out/"summary.json",result);return result
