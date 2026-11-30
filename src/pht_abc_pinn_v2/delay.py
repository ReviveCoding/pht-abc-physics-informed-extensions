"""Measured PHT refinement delay and completion checks on a common prefix.

This is an operational-cost replay through the declared monotone damage model,
not hardware maintenance, not a calibrated physical-world safety certificate.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from pht_abc_pinn.nn import MLP
from pht_abc_pinn_v2 import pht


CONFIG={"horizon":20.,"physical_seconds_per_pht_time_unit":[1.,.01,.001],
    "verification_budget_seconds":.02,"commit_budget_seconds":.0001,
    "posterior_order":256,"physical_failure_cost":1.,
    "cdf_numeric_tolerance":2e-7,
    "common_prefix":"Both policies share the same measured refinement, verification and commit-record latency",
    "scope":"Fixed learned clock, generator uniform oracle prior and numerical posterior; runtime replay, not real maintenance"}


def scalar_cdf(value):
    """Validate a scalar numerical CDF without silently accepting arrays/NaNs."""
    arr=np.asarray(value)
    if arr.shape!=():raise ValueError("CDF must return exactly one scalar")
    value=float(arr)
    if not math.isfinite(value) or value < -1e-12 or value > 1+1e-12:
        raise ValueError("CDF must be finite and in [0,1]")
    return float(np.clip(value,0,1))


def conditional_remaining_failure(f_horizon,f_prefix):
    f_horizon,f_prefix=scalar_cdf(f_horizon),scalar_cdf(f_prefix)
    if f_prefix>f_horizon+CONFIG["cdf_numeric_tolerance"]:
        raise ValueError("The common-prefix failure probability exceeds horizon risk")
    if 1-f_prefix<=1e-14:return 0.
    return float(np.clip((f_horizon-f_prefix)/(1-f_prefix),0,1))


def conditional_lower(initial_lower,f_completion_bound):
    initial_lower=scalar_cdf(initial_lower);f_completion_bound=scalar_cdf(f_completion_bound)
    if 1-f_completion_bound<=1e-14:return 0.
    return float(max(0.,(initial_lower-f_completion_bound)/(1-f_completion_bound)))


def operational_cost(f_horizon,f_prefix,maintenance_cost,switch):
    """Same prefix failure cost, conditional surviving mass and remaining risk."""
    f_horizon=scalar_cdf(f_horizon);f_prefix=scalar_cdf(f_prefix)
    if not 0<=maintenance_cost<=1:raise ValueError("Normalized maintenance cost must lie in [0,1]")
    conditional_remaining_failure(f_horizon,f_prefix)
    return float(f_prefix+(1-f_prefix)*maintenance_cost) if switch else f_horizon


def _commit_record(proposed):
    # Actual measured CPU bookkeeping only. No physical maintenance is sent.
    return {"requested_action":"maintain" if proposed else "operate","prepared":True}


def completion_check(initial_decision,initial_lower,maintenance_cost,refinement_seconds,
                     seconds_per_unit,cdf,*,horizon=20.,verification_budget=.02,
                     commit_budget=.0001,now=perf_counter,commit=_commit_record):
    """Compare stale and completion-aware decisions at one measured endpoint.

    The checker allocates a fixed verification+commit deadline before reading
    F(d_bound). An observed budget overrun aborts both comparison policies.
    """
    values=[initial_lower,maintenance_cost,refinement_seconds,seconds_per_unit,horizon,verification_budget,commit_budget]
    if not all(math.isfinite(float(x)) for x in values):raise ValueError("Finite inputs required")
    if initial_decision not in {"replace","operate","unresolved"}:raise ValueError("Unknown initial decision")
    if seconds_per_unit<=0 or horizon<=0 or refinement_seconds<0 or verification_budget<0 or commit_budget<0:
        raise ValueError("Invalid elapsed-time or budget parameters")
    if not 0<=initial_lower<=1 or not 0<=maintenance_cost<=1:raise ValueError("Invalid probability/cost")
    d_bound=(refinement_seconds+verification_budget+commit_budget)/seconds_per_unit
    started=now();f_bound=None;lower_after=None;proposal=False
    if initial_decision=="unresolved":reason="unresolved"
    elif initial_decision=="operate":reason="continue_incumbent"
    elif d_bound>=horizon:reason="completion_bound_deadline"
    else:
        f_bound=scalar_cdf(cdf(d_bound))
        lower_after=conditional_lower(initial_lower,f_bound)
        proposal=lower_after>maintenance_cost
        reason="approved" if proposal else "remaining_risk_not_certified"
    verification_end=now();verification_elapsed=verification_end-started
    if verification_elapsed<0:raise ValueError("Monotone timer required")
    verifier_overrun=verification_elapsed>verification_budget
    if verifier_overrun:
        proposal=False;reason="verification_overrun"
    record=commit(proposal)
    ended=now();commit_elapsed=ended-verification_end
    if commit_elapsed<0:raise ValueError("Monotone timer required")
    commit_overrun=commit_elapsed>commit_budget
    common_overrun=verifier_overrun or commit_overrun or ended-started>verification_budget+commit_budget
    if commit_overrun:reason="commit_overrun"
    actual_seconds=refinement_seconds+(ended-started)
    actual_delay=actual_seconds/seconds_per_unit
    actual_deadline=actual_delay>=horizon
    if actual_deadline:reason="actual_deadline"
    completion_switch=bool(proposal and not common_overrun and not actual_deadline)
    stale_switch=bool(initial_decision=="replace" and not common_overrun and not actual_deadline)
    return {"initial_decision":initial_decision,"refinement_seconds":refinement_seconds,
        "physical_seconds_per_unit":seconds_per_unit,"completion_bound_delay":d_bound,
        "actual_completion_seconds":actual_seconds,"actual_completion_delay":actual_delay,
        "verification_seconds":verification_elapsed,"commit_record_seconds":commit_elapsed,
        "verification_overrun":bool(verifier_overrun),"commit_overrun":bool(commit_overrun),
        "common_overrun":bool(common_overrun),"actual_deadline":bool(actual_deadline),
        "completion_bound_deadline":bool(d_bound>=horizon),
        "cdf_at_completion_bound":f_bound,"conditional_failure_lower_bound":lower_after,
        "completion_reason":reason,"stale_switch":stale_switch,"completion_switch":completion_switch,
        "commit_record_prepared":bool(record["prepared"])}


class PHTPosteriorCDF:
    """Every policy call performs the numerical posterior computation afresh."""
    def __init__(self,observations,clock,order=256):
        self.observations=observations;self.clock=clock;self.order=order
        self.calls=0

    def __call__(self,elapsed):
        if not math.isfinite(elapsed) or elapsed<0:raise ValueError("A nonnegative finite elapsed time is required")
        self.calls+=1
        if elapsed==0:return 0.
        result=pht.posterior_predict(self.observations,self.clock,pht.generator_prior(),horizons=(float(elapsed),),order=self.order)
        return scalar_cdf(result["failure_probability"][0,0])


def select_initial_rows(traces):
    groups={}
    for row in traces:
        key=(row["case_id"],row["method"],float(row["decision_threshold"]))
        groups.setdefault(key,[]).append(row)
    selected=[]
    for key,rows in sorted(groups.items()):
        rows=sorted(rows,key=lambda r:(r["step"],r["cumulative_seconds"]))
        resolved=[r for r in rows if r["resolved"]]
        row=dict(resolved[0] if resolved else rows[-1])
        row["selected_at_first_resolution"]=bool(resolved)
        if not resolved:row["decision"]="unresolved"
        selected.append(row)
    return selected


def _load_case(directory,case_id):
    match=re.fullmatch(r"seed(\d+)_(known_correct|nonlinear_clock)_unit(\d+)",case_id)
    if match is None:raise ValueError(f"Unrecognized case id: {case_id}")
    seed=int(match.group(1));law=match.group(2)
    with np.load(directory/f"refinement_case_{seed}_{law}.npz",allow_pickle=False) as d:
        observations=pht.Observations(d["times"].copy(),d["loads"].copy(),d["sensor"].copy(),d["future_load"].copy(),float(d["noise_sd"]))
    clock=pht.NeuralClock(11)
    clock.net=MLP.load(directory/"models"/f"clock_{seed}_{law}_11.npz")
    return seed,law,observations,clock


def run_experiment(output_dir:Path,seeds:list[int])->dict:
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    source=output_dir.parent/"pht";started=perf_counter()
    traces=json.loads((source/"refinement_traces.json").read_text())
    initial=select_initial_rows(traces);rows=[];case_objects={}
    checks={"initial_interval_reference_violations":0,"reference_probability_disagreements":0,
        "cdf_monotonicity_violations":0,"completion_harmful_switches":0,"stale_harmful_switches":0,
        "completion_switch_after_deadline_or_overrun":0,"nonshared_prefix_cost_violations":0}
    for row in initial:
        case=row["case_id"]
        if case not in case_objects:
            data_seed,law,observations,clock=_load_case(source,case)
            if data_seed not in seeds:continue
            numerical_cdf=PHTPosteriorCDF(observations,clock,CONFIG["posterior_order"])
            eval_start=perf_counter();fh=numerical_cdf(CONFIG["horizon"]);eval_seconds=perf_counter()-eval_start
            case_objects[case]=(data_seed,law,numerical_cdf,fh,eval_seconds)
        data_seed,law,cdf,fh,fh_seconds=case_objects[case]
        if abs(float(row["horizon"])-CONFIG["horizon"])>1e-12:raise ValueError("Input refinement horizon must be the original H=20")
        interval_ok=float(row["lower"])-CONFIG["cdf_numeric_tolerance"]<=fh<=float(row["upper"])+CONFIG["cdf_numeric_tolerance"]
        checks["initial_interval_reference_violations"]+=int(not interval_ok)
        checks["reference_probability_disagreements"]+=int(abs(fh-float(row["reference_probability"]))>CONFIG["cdf_numeric_tolerance"])
        for scale in CONFIG["physical_seconds_per_pht_time_unit"]:
            calls_before=cdf.calls
            checked=completion_check(row["decision"],float(row["lower"]),float(row["decision_threshold"]),
                float(row["cumulative_seconds"]),scale,cdf,horizon=CONFIG["horizon"],
                verification_budget=CONFIG["verification_budget_seconds"],commit_budget=CONFIG["commit_budget_seconds"])
            policy_cdf_calls=cdf.calls-calls_before
            eval_start=perf_counter()
            capped_delay=min(checked["actual_completion_delay"],CONFIG["horizon"])
            fd=fh if capped_delay>=CONFIG["horizon"] else cdf(capped_delay)
            evaluation_seconds=perf_counter()-eval_start
            monotone=fd<=fh+CONFIG["cdf_numeric_tolerance"]
            checks["cdf_monotonicity_violations"]+=int(not monotone)
            remaining=conditional_remaining_failure(fh,fd)
            threshold=float(row["decision_threshold"])
            stale_cost=operational_cost(fh,fd,threshold,checked["stale_switch"])
            completion_cost=operational_cost(fh,fd,threshold,checked["completion_switch"])
            stale_gain=fh-stale_cost;completion_gain=fh-completion_cost
            stale_harm=checked["stale_switch"] and stale_gain < -CONFIG["cdf_numeric_tolerance"]
            completion_harm=checked["completion_switch"] and completion_gain < -CONFIG["cdf_numeric_tolerance"]
            checks["stale_harmful_switches"]+=int(stale_harm);checks["completion_harmful_switches"]+=int(completion_harm)
            checks["completion_switch_after_deadline_or_overrun"]+=int(checked["completion_switch"] and (checked["actual_deadline"] or checked["common_overrun"]))
            # The identity explicitly accounts for failure before completion.
            shared=abs(fd+(1-fd)*remaining-fh)<=CONFIG["cdf_numeric_tolerance"]
            checks["nonshared_prefix_cost_violations"]+=int(not shared)
            rows.append({"case_id":case,"data_seed":data_seed,"law":law,"method":row["method"],
                "decision_threshold":threshold,"selected_step":row["step"],"selected_cells":row["cells"],
                "first_resolution":row["selected_at_first_resolution"],"initial_lower":row["lower"],"initial_upper":row["upper"],
                **checked,"policy_cdf_calls":policy_cdf_calls,"horizon":CONFIG["horizon"],
                "f_horizon_evaluator":fh,"f_prefix_evaluator":fd,"surviving_mass_evaluator":1-fd,
                "conditional_remaining_failure_evaluator":remaining,"incumbent_operational_cost":fh,
                "stale_operational_cost":stale_cost,"completion_operational_cost":completion_cost,
                "stale_operational_gain":stale_gain,"completion_operational_gain":completion_gain,
                "stale_harmful_switch":bool(stale_harm),"completion_harmful_switch":bool(completion_harm),
                "evaluator_seconds_excluded_from_policy_delay":evaluation_seconds,
                "f_horizon_evaluation_seconds_excluded":fh_seconds,"initial_interval_contains_numerical_reference":interval_ok})
    if not rows:raise ValueError("No matching refinement cases")
    with (output_dir/"delay_trials.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (output_dir/"delay_trials.json").write_text(json.dumps(rows,indent=2,allow_nan=False))
    summaries=[]
    for scale in CONFIG["physical_seconds_per_pht_time_unit"]:
        for method in sorted({r["method"] for r in rows}):
            rr=[r for r in rows if r["physical_seconds_per_unit"]==scale and r["method"]==method]
            summaries.append({"physical_seconds_per_unit":scale,"method":method,"repeated_rows":len(rr),
                "selected_posterior_cases":len({r["case_id"] for r in rr}),
                "unresolved":sum(r["initial_decision"]=="unresolved" for r in rr),
                "completion_bound_deadlines":sum(r["completion_bound_deadline"] for r in rr),
                "actual_deadlines":sum(r["actual_deadline"] for r in rr),
                "verification_overruns":sum(r["verification_overrun"] for r in rr),
                "commit_overruns":sum(r["commit_overrun"] for r in rr),
                "stale_switches":sum(r["stale_switch"] for r in rr),"completion_switches":sum(r["completion_switch"] for r in rr),
                "stale_harmful_switches":sum(r["stale_harmful_switch"] for r in rr),
                "completion_harmful_switches":sum(r["completion_harmful_switch"] for r in rr),
                "mean_stale_operational_gain":float(np.mean([r["stale_operational_gain"] for r in rr])),
                "mean_completion_operational_gain":float(np.mean([r["completion_operational_gain"] for r in rr])),
                "mean_measured_completion_seconds":float(np.mean([r["actual_completion_seconds"] for r in rr]))})
    result={"module":"delay_v2","status":"completed","config":CONFIG,"data_seeds":seeds,
        "input_refinement_directory":"../pht","selected_posterior_cases":len(case_objects),"repeated_comparison_rows":len(rows),
        "independence":"Six selected posterior cases from three data replications; methods, thresholds and time scales repeat the same cases and are not independent trials.",
        "results":summaries,"checks":checks,
        "limitations":["Physical evolution is replayed by advancing the same monotone cumulative-exposure model by measured CPU latency; no real asset was run or maintained.",
            "The generator-uniform prior is an oracle comparator and the learned clock remains fixed; neither prior/clock uncertainty nor model discrepancy is enclosed.",
            "Posterior CDFs and initial refinement bounds are numerical, so zero observed harmful switches is not a formal physical safety guarantee.",
            "Commit time measures decision-record CPU work only, excluding any hardware intervention actuation time.",
            "Both policies use the same measured completion endpoint and common failure prefix. This comparison isolates completion checks, not policy CPU speed.",
            "Operational gains exclude the monetary opportunity cost of computation. End-to-end scheduler economics are evaluated separately in clock.py.",
            "The fixed .02 second verification budget can conservatively reject a useful action at fast physical time scales."],
        "elapsed_seconds":perf_counter()-started}
    (output_dir/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,default=Path("results/v2/delay"));p.add_argument("--seeds",nargs="+",type=int,default=[101,202,303])
    a=p.parse_args();result=run_experiment(a.output,a.seeds)
    print(json.dumps({"checks":result["checks"],"rows":result["repeated_comparison_rows"],"seconds":result["elapsed_seconds"]},indent=2))
