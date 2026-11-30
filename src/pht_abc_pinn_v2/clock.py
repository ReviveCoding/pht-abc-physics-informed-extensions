"""Computation admission, calibrated scheduling and measured selector overhead.

The finite outcome law stays known, which makes cheap exact evaluation a strong
baseline. Hardware selector time is measured; search/verification/commit times
inside that law remain simulated. Marginal calibration is not a deterministic
per-state or per-realization safety claim. Actual refinement trace replay is
reported separately and never relabeled as an online learned controller.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from pht_abc_pinn.clock import (
    computation_features, counterexamples, evaluate_computation, generate_cases,
    gain_per_time_score, mean_independent_score,
)
from pht_abc_pinn.nn import MLP, Standardizer, mse_loss_grad

SELECTOR_COST_RATE = .02
LATENCY_BUDGET_SECONDS = .00025
PHYSICAL_SECONDS_PER_UNIT = (1., .001)


def admissible(query,deadline,delay=0.):
    """A valid minimum completion time, not average time, permits admission."""
    minimum=min(o.search_time for o in query.outcomes)+query.verification_time+query.commit_time
    return query.compatible and delay+minimum<=deadline


def delayed_value(query,deadline,hazards,delay=0.,selector_rate=SELECTOR_COST_RATE):
    hazards=np.asarray(hazards,dtype=float)
    if delay<0 or selector_rate<0:
        raise ValueError("Negative delay or cost")
    selector_cost=selector_rate*min(deadline,delay)
    if query is None:
        return {"net_gains":np.full(len(hazards),-selector_cost),
                "operational_gains":np.zeros(len(hazards)),"unsafe_switches":0,
                "selector_cost":selector_cost,"query_cost":np.zeros(len(hazards))}
    query.validate(len(hazards))
    operational=np.zeros(len(hazards)); query_cost=np.zeros(len(hazards)); unsafe=0
    for outcome in query.outcomes:
        p=np.asarray(outcome.probabilities)
        work=outcome.search_time+query.verification_time+query.commit_time
        total=delay+work
        query_cost+=p*query.cost_rate*min(max(0.,deadline-delay),work)
        gain=np.asarray(outcome.initial_gains)-total*np.asarray(outcome.gain_decay)
        if query.compatible and total<=deadline and np.min(gain)>=0:
            operational+=p*np.exp(-hazards*total)*gain
            unsafe+=int(np.min(gain)<0)
    return {"net_gains":operational-query_cost-selector_cost,
            "operational_gains":operational,"unsafe_switches":unsafe,
            "selector_cost":selector_cost,"query_cost":query_cost}


def pack_case(case):
    queries=case["queries"]
    return {"probabilities":np.asarray([[o.probabilities for o in q.outcomes] for q in queries]),
            "search":np.asarray([[o.search_time for o in q.outcomes] for q in queries]),
            "gains":np.asarray([[o.initial_gains for o in q.outcomes] for q in queries]),
            "decays":np.asarray([[o.gain_decay for o in q.outcomes] for q in queries]),
            "completion":np.asarray([q.verification_time+q.commit_time for q in queries]),
            "cost_rate":np.asarray([q.cost_rate for q in queries]),
            "compatible":np.asarray([q.compatible for q in queries]),
            "deadline":case["deadline"],"hazards":np.asarray(case["hazards"])}


def vector_values(packed,delay=0.,selector_rate=SELECTOR_COST_RATE):
    work=packed["search"]+packed["completion"][:,None]
    end=work+delay
    gain=packed["gains"]-end[:,:,None]*packed["decays"]
    accepted=(end<=packed["deadline"]) & packed["compatible"][:,None] & (gain.min(axis=2)>=0)
    operation=(packed["probabilities"]*np.exp(-end[:,:,None]*packed["hazards"])*gain*accepted[:,:,None]).sum(axis=1)
    cost=(packed["probabilities"]*np.minimum(work,max(0.,packed["deadline"]-delay))[:,:,None]).sum(axis=1)*packed["cost_rate"][:,None]
    selector=selector_rate*min(delay,packed["deadline"])
    return operation-cost-selector


def features(case,delay):
    return np.asarray([np.r_[computation_features(q,case["deadline"],case["hazards"]),delay]
                       for q in case["queries"]])


def training_arrays(cases):
    x,y=[],[]
    for case in cases:
        packed=pack_case(case)
        for delay in (0.,LATENCY_BUDGET_SECONDS,LATENCY_BUDGET_SECONDS/.001):
            x.extend(features(case,delay)); y.extend(vector_values(packed,delay).min(axis=1))
    return np.asarray(x),np.asarray(y)[:,None]


def fit_scheduler(train,val,initialization_seed,steps=800):
    x,y=training_arrays(train); xv,yv=training_arrays(val)
    xs,ys=Standardizer.fit(x),Standardizer.fit(y)
    x,xv=xs.transform(x),xs.transform(xv); y,yv=ys.transform(y),ys.transform(yv)
    model=MLP(x.shape[1],(32,32),1,initialization_seed)
    rng=np.random.default_rng(initialization_seed+7719)
    best=float("inf"); best_step=0; state=model.get_state(); history=[]
    start=perf_counter()
    for step in range(steps):
        ids=rng.integers(0,len(x),128)
        loss=model.train_batch(x[ids],lambda out:mse_loss_grad(out,y[ids]),lr=.002)
        if (step+1)%50==0:
            mse=float(np.mean((model.predict(xv)-yv)**2))
            history.append({"step":step+1,"train_loss":loss,"validation_mse":mse})
            if mse<best:
                best,best_step,state=mse,step+1,model.get_state()
    model.set_state(state)
    return model,xs,ys,{"initialization_seed":initialization_seed,"parameters":model.parameter_count,
                        "selected_step":best_step,"validation_mse":best,
                        "training_seconds":perf_counter()-start,"history":history}


def predict(model,xs,ys,case,delay):
    return ys.inverse_transform(model.predict(xs.transform(features(case,delay)))).ravel()


def conformal_upper_quantile(scores,alpha):
    scores=np.asarray(scores,dtype=float)
    k=math.ceil((len(scores)+1)*(1-alpha))
    return math.inf if k>len(scores) else float(np.sort(scores)[k-1])


def calibration_margin(model,xs,ys,cases,alpha=.1):
    for case in cases:
        if any(h<0 for h in case["hazards"]) or any(
                q.cost_rate>SELECTOR_COST_RATE or any(d<0 for o in q.outcomes for d in o.gain_decay)
                for q in case["queries"]):
            raise ValueError("Latency envelope requires nonnegative decay/hazards and selector rate >= query rate")
    scores=[]
    for case in cases:
        packed=pack_case(case); errors=[]
        for scale in PHYSICAL_SECONDS_PER_UNIT:
            delay=LATENCY_BUDGET_SECONDS/scale
            errors.extend(predict(model,xs,ys,case,delay)-vector_values(packed,delay).min(axis=1))
        scores.append(max(errors))
    return max(0.,conformal_upper_quantile(scores,alpha)),scores


def select_policy(method,case,model,xs,ys,margin,scale):
    """Measured region contains admission, feature construction and selection."""
    start=perf_counter(); queries=case["queries"]
    if method=="no_op":
        return -1,0.,False
    if method=="exact_vectorized":
        values=vector_values(pack_case(case)).min(axis=1)
    elif method in ("gain_per_time","mean_runtime"):
        admitted=np.array([admissible(q,case["deadline"]) for q in queries])
        fn=gain_per_time_score if method=="gain_per_time" else mean_independent_score
        values=np.array([fn(q,case["deadline"],case["hazards"]) if ok else -np.inf for q,ok in zip(queries,admitted)])
    else:
        budget=LATENCY_BUDGET_SECONDS/scale if method=="calibrated_budget_nn" else 0.
        admitted=np.ones(len(queries),dtype=bool) if method=="unfiltered_nn" else np.array([admissible(q,case["deadline"],budget) for q in queries])
        if not admitted.any():
            elapsed=perf_counter()-start
            return -1,elapsed,method=="calibrated_budget_nn" and elapsed>LATENCY_BUDGET_SECONDS
        values=predict(model,xs,ys,case,budget)
        if method=="calibrated_budget_nn":
            values-=margin
        values=np.where(admitted,values,-np.inf)
    choice=int(np.argmax(np.r_[0.,values]))-1
    elapsed=perf_counter()-start
    overrun=method=="calibrated_budget_nn" and elapsed>LATENCY_BUDGET_SECONDS
    if overrun:
        choice=-1
    return choice,elapsed,overrun


def replay_refinement_traces(results_root:Path):
    """Consume actual exported intervals and runtimes in a static decision task.

    Certified interval stop is prospective. Earliest reference-correct point
    is an evaluation oracle, never a deployable schedule. No synthetic gain
    decay is attached to these measured traces.
    """
    records=[]; sources=[]
    integration=results_root/"integration"/"refinement_traces.json"
    if integration.exists():
        sources.append(str(integration))
        for group in json.loads(integration.read_text()):
            if group["kind"] not in ("event_likelihood_mass","likelihood_mass_only"):
                continue
            records.append({"source":"order_integration","case_id":group["case_id"],"method":group["kind"],
                            "threshold":group["decision_threshold"],"reference":group["reference_probability"],
                            "setup_seconds":group["support_build_seconds"],"trace":group["trace"]})
    pht=results_root/"pht"/"refinement_traces.json"
    if pht.exists():
        sources.append(str(pht))
        raw=json.loads(pht.read_text())
        # PHT's JSON contract is normalized again by the final runner if needed.
        rows=raw if isinstance(raw,list) else raw.get("traces",[])
        grouped={}
        for r in rows:
            if "trace" in r:
                ref=r.get("reference_probability",r.get("reference"))
                if ref is not None:
                    records.append({"source":"pht","case_id":str(r.get("case_id")),"method":r.get("method","unknown"),
                                    "threshold":float(r.get("decision_threshold",.5)),"reference":float(ref),
                                    "setup_seconds":0.,"trace":r["trace"]})
            elif all(k in r for k in ("case_id","method","lower","upper","reference_probability")):
                key=(str(r["case_id"]),r["method"],float(r.get("decision_threshold",.5)))
                grouped.setdefault(key,[]).append(r)
        for (case_id,method,threshold),trace in grouped.items():
            trace.sort(key=lambda x:x.get("step",x.get("cells",0)))
            records.append({"source":"pht","case_id":case_id,"method":method,"threshold":threshold,
                            "reference":float(trace[0]["reference_probability"]),"setup_seconds":0.,"trace":trace})
    output=[]
    for group in records:
        trace=group["trace"]; c=group["threshold"]; ref=group["reference"]
        usable=[r for r in trace if all(k in r for k in ("lower","upper","cumulative_seconds"))]
        if not usable:
            continue
        first=next((r for r in usable if r["upper"]<c or r["lower"]>c),None)
        final=usable[-1]
        correct=first is None or (first["lower"]>c)==(ref>c)
        overhead_start=perf_counter()
        _=next((r for r in usable if r["upper"]<c or r["lower"]>c),None)
        verifier_seconds=perf_counter()-overhead_start
        full=group["setup_seconds"]+final["cumulative_seconds"]
        stopped=group["setup_seconds"]+(first or final)["cumulative_seconds"]+verifier_seconds
        output.append({"source":group["source"],"case_id":group["case_id"],"method":group["method"],
                       "threshold":c,"reference_probability":ref,"resolved":first is not None,
                       "wrong_resolved_decision":not correct,"full_seconds":full,"stop_seconds":stopped,
                       "stop_check_seconds":verifier_seconds,"saved_seconds":full-stopped,
                       "final_width":final["upper"]-final["lower"]})
    return {"sources":sources,"rows":output,"scope":"Static decision replay of actually generated intervals and measured refinement cost; not online NN planning or a physical intervention."}


def _csv(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def run_experiment(output_dir:Path,seeds:list[int]):
    start=perf_counter(); output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    rows=[];training=[];calibration=[]
    methods=("no_op","gain_per_time","mean_runtime","unfiltered_nn","filtered_nn","calibrated_budget_nn","exact_vectorized")
    for seed in seeds:
        train=generate_cases(450,seed+71000);val=generate_cases(100,seed+72000)
        cal=generate_cases(240,seed+73000);test=generate_cases(160,seed+74000)
        for init in (11,29):
            model,xs,ys,info=fit_scheduler(train,val,init); info["data_seed"]=seed;training.append(info)
            margin,scores=calibration_margin(model,xs,ys,cal)
            model.save(output_dir/f"scheduler_{seed}_{init}.npz")
            np.savez_compressed(output_dir/f"normalization_{seed}_{init}.npz",xmean=xs.mean,xscale=xs.scale,
                                ymean=ys.mean,yscale=ys.scale,calibration_scores=np.asarray(scores))
            violations=0
            # Warm numerical kernels on training data before timing test policies.
            for warm in train[:20]:
                for method in methods[1:]:
                    select_policy(method,warm,model,xs,ys,margin,1.)
            for case_index,case in enumerate(test):
                packed=pack_case(case); ideal=max(0.,float(vector_values(packed).min(axis=1).max()))
                score=max(float(np.max(predict(model,xs,ys,case,LATENCY_BUDGET_SECONDS/scale)
                                       -vector_values(packed,LATENCY_BUDGET_SECONDS/scale).min(axis=1)))
                          for scale in PHYSICAL_SECONDS_PER_UNIT)
                violations+=int(score>margin)
                for scale in PHYSICAL_SECONDS_PER_UNIT:
                    for method in methods:
                        choice,elapsed,overrun=select_policy(method,case,model,xs,ys,margin,scale)
                        delay=elapsed/scale
                        selected=case["queries"][choice] if choice>=0 else None
                        value=delayed_value(selected,case["deadline"],case["hazards"],delay)
                        net=value["net_gains"]; robust=float(net.min())
                        rows.append({"data_seed":seed,"initialization_seed":init,"case_id":case_index,
                                     "physical_seconds_per_unit":scale,"method":method,"query":choice,
                                     "measured_selector_seconds":elapsed,"modeled_selector_delay":delay,
                                     "robust_net_value":robust,"model0_net_value":float(net[0]),"model1_net_value":float(net[1]),
                                     "negative_net":robust<-1e-12,"unsafe_switches":value["unsafe_switches"],
                                     "ideal_zero_overhead_pure_value":ideal,"regret_to_ideal":ideal-robust,
                                     "latency_budget_overrun":overrun,"calibration_margin":margin,
                                     "admitted_feasible":choice<0 or admissible(selected,case["deadline"]),
                                     "minimum_completion_feasible_after_selector":choice<0 or admissible(selected,case["deadline"],delay),
                                     "selector_cost":value["selector_cost"]})
            calibration.append({"data_seed":seed,"initialization_seed":init,"calibration_cases":len(cal),
                                "test_cases":len(test),"alpha":.1,"one_sided_margin":margin,
                                "joint_actions_and_scales_violation_count":violations})
    summary={}
    for scale in PHYSICAL_SECONDS_PER_UNIT:
        table={}
        for method in methods:
            group=[r for r in rows if r["method"]==method and r["physical_seconds_per_unit"]==scale]
            table[method]={"rows":len(group),"unique_test_cases":len(seeds)*160,
                           "mean_robust_net_value":float(np.mean([r["robust_net_value"] for r in group])),
                           "negative_net_fraction":float(np.mean([r["negative_net"] for r in group])),
                           "negative_issued_queries":sum(r["negative_net"] and r["query"]>=0 for r in group),
                           "negative_selector_only_noops":sum(r["negative_net"] and r["query"]<0 for r in group),
                           "mean_negative_net_loss":float(np.mean([max(0.,-r["robust_net_value"]) for r in group])),
                           "mean_selector_seconds":float(np.mean([r["measured_selector_seconds"] for r in group])),
                           "median_selector_seconds":float(np.median([r["measured_selector_seconds"] for r in group])),
                           "mean_regret_to_ideal":float(np.mean([r["regret_to_ideal"] for r in group])),
                           "unsafe_switches":sum(r["unsafe_switches"] for r in group),
                           "latency_budget_overruns":sum(r["latency_budget_overrun"] for r in group),
                           "no_op_fraction":float(np.mean([r["query"]<0 for r in group]))}
        summary[str(scale)]=table
    replay=replay_refinement_traces(output_dir.parent)
    _csv(output_dir/"cases.csv",rows);_csv(output_dir/"refinement_replay.csv",replay["rows"])
    replay_summary={}
    for source in sorted({r["source"] for r in replay["rows"]}):
        group=[r for r in replay["rows"] if r["source"]==source]
        replay_summary[source]={"rows":len(group),"unique_cases":len({r["case_id"] for r in group}),
                                "resolved_rows":sum(r["resolved"] for r in group),
                                "wrong_resolved":sum(r["wrong_resolved_decision"] for r in group),
                                "mean_full_seconds":float(np.mean([r["full_seconds"] for r in group])),
                                "mean_stop_seconds":float(np.mean([r["stop_seconds"] for r in group]))}
    result={"branch":"clock","status":"completed","config":{"data_seeds":seeds,"init_seeds":[11,29],
            "train_cases_per_seed":450,"validation_cases":100,"calibration_cases":240,"test_cases":160,
            "physical_seconds_per_unit":PHYSICAL_SECONDS_PER_UNIT,"selector_cost_rate":SELECTOR_COST_RATE,
            "selector_latency_budget_seconds":LATENCY_BUDGET_SECONDS},"policy_metrics":summary,
            "calibration":calibration,"training":training,"refinement_replay":replay_summary,
            "counterexamples":counterexamples(),"runtime_seconds":perf_counter()-start,
            "limitations":["Synthetic finite outcome laws remain fully known; cheap exact enumeration is the primary comparator.",
                           "Measured feature/admission/selector time is charged; query search, verification and commit times in the finite law are simulated, not executed hardware work.",
                           "Latency overrun causes no-op but still pays already spent selector cost; calibrated NN is not guaranteed nonnegative net value for every case.",
                           "Conformal margin has marginal simultaneous action-and-scale coverage under exchangeability for a frozen model; it is not conditional or per-realization safety.",
                           "The conservative latency envelope requires nonnegative gain decays/hazards and selector cost rate >= each query cost rate, which is checked for calibration cases and holds for the declared generator.",
                           "The original objective min_m E_m[net gain] is retained; this is distinct from min_m(V_new-V_baseline).",
                           "Trace replay consumes real PHT/order bounds for static decision stopping; a trained online state-changing computation planner is not claimed.",
                           "Two initializations share each test case and are not independent data repeats."]}
    (output_dir/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    (output_dir/"training.json").write_text(json.dumps(training,indent=2,allow_nan=False))
    return result


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=Path("results/v2/clock"))
    p.add_argument("--seeds",nargs="+",type=int,default=[101,202,303]);a=p.parse_args()
    r=run_experiment(a.out,a.seeds)
    print(json.dumps({"branch":r["branch"],"policy_metrics":r["policy_metrics"],"runtime_seconds":r["runtime_seconds"]},indent=2))
