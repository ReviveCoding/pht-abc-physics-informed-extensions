"""Passive UQ acquisition: feasibility, first attainment and diagnostic rollout.

Policies receive only observations. Hidden lifetimes appear in the evaluator,
the reveal oracle and independent conditional planning simulations. Model
misspecification can affect efficiency without changing U >= complete score.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import csv
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import betainc, betaincinv, betaln, logsumexp

from pht_abc_pinn.uq import FrozenScore, ObservationState, conformal_rank, upper_quantile, wilson_interval


CONFIG={"independent_data_seeds":[101,202,303],"cohorts_per_seed":100,
    "n_calibration":39,"alpha":.1,"target_quantile":.8,"budgets":[1.,3.,6.],
    "setup_cost_per_query":.02,"max_queries":128,"min_duration":1e-8,
    "planning_draws":12,"max_rollout_candidates":7,"diagnostic_duration":.12,
    "planners":["correct","misspecified"],
    "policies":["random","rank_cost","expected_pass_per_cost","diagnostic_rollout"],
    "budget_unit":"sum of actually observed additional individual durations plus .02 setup per query",
    "stop_rule":"Stop immediately at the first primary target attainment; no secondary sharpening",
    "future_plan_id":"passive_fixed_operating_plan_v2"}


def rul_horizon_quantile_target(frozen_prediction,positive_scale,required_horizon):
    """Convert L_new = L_hat-s*q >= h into the SAME frozen-score target."""
    if not np.isfinite(positive_scale) or positive_scale<=0:
        raise ValueError("A finite positive frozen scale is required")
    return float((frozen_prediction-required_horizon)/positive_scale)


class PassiveTaskOracle:
    """The future operating plan is frozen along with the scoring snapshot."""
    def __init__(self,lifetimes,initial_followup,features,score,setup=.02,plan_id=CONFIG["future_plan_id"]):
        self._lifetimes=np.array(lifetimes,float)
        follow=np.array(initial_followup,float)
        if len(follow)!=len(self._lifetimes) or np.any(self._lifetimes<0) or np.any(follow<0):
            raise ValueError("Invalid lifetimes or followup")
        self.state=ObservationState(score,np.asarray(features).copy(),np.minimum(follow,self._lifetimes),self._lifetimes<=follow)
        self.setup=float(setup);self.plan_id=plan_id;self._token=score.token

    def observe(self,index,duration,budget,plan_id=None):
        if plan_id is not None and plan_id!=self.plan_id:
            raise ValueError("The future operating plan must remain fixed")
        s=self.state
        if s.score.token!=self._token:
            raise ValueError("Frozen scoring snapshot changed")
        if s.failed[index] or duration<=0 or duration+self.setup>budget-s.cost+1e-12:
            raise ValueError("Action can exceed the actual cost budget or is invalid")
        old=s.censor_or_event[index]
        end=min(old+duration,self._lifetimes[index])
        spent=max(0.,end-old)+self.setup
        s.censor_or_event[index]=end
        s.failed[index]=self._lifetimes[index]<=old+duration
        s.cost+=spent;s.queries+=1
        return spent


def feasibility(state,remaining,target=.8,alpha=.1,setup=.02,max_queries=128):
    """Truth-free necessary lower bounds; never infer failure from its model."""
    upper=state.upper_scores;k=conformal_rank(len(upper),alpha)
    if k>len(upper):
        return {"reason":"rank_exceeds_n","needed":k,"lower_cost":None}
    passed=upper<=target+1e-12
    need=max(0,k-int(passed.sum()))
    if need==0:
        return {"reason":"target_reached","needed":0,"lower_cost":0.}
    fixed_high=int(np.sum(state.failed & ~passed))
    eligible=np.flatnonzero(~state.failed & ~passed)
    if fixed_high>len(upper)-k or len(eligible)<need:
        return {"reason":"irreversible_failures","needed":need,"lower_cost":None}
    if max_queries-state.queries<need:
        return {"reason":"query_cap_lower_bound","needed":need,"lower_cost":None}
    required=np.maximum((upper[eligible]-target)*state.score.scale[eligible],0)+setup
    lower=float(np.partition(required,need-1)[:need].sum())
    if lower>remaining+1e-12:
        return {"reason":"cost_lower_bound","needed":need,"lower_cost":lower}
    return {"reason":"potentially_feasible","needed":need,"lower_cost":lower}


def beta_parameters(features,planner="correct"):
    x=np.asarray(features)
    slow=np.stack([x>0,x<0])
    if planner=="misspecified":
        slow=np.stack([x>0,x>0])
    elif planner!="correct":
        raise ValueError("Unknown planning model")
    return np.where(slow,2.,4.),np.where(slow,8.,4.)


def planning_posterior(state,planner="correct"):
    a,b=beta_parameters(state.features,planner)
    score=(state.score.lower_prediction-state.censor_or_event)/state.score.scale
    value=np.clip(score,1e-14,1-1e-14)
    pdf=(a-1)*np.log(value)+(b-1)*np.log1p(-value)-betaln(a,b)-np.log(state.score.scale)
    cdf=np.log(np.maximum(betainc(a,b,np.clip(score,0,1)),1e-300))
    lp=np.where(state.failed[None,:],pdf,cdf).sum(axis=1)-math.log(2)
    return np.exp(lp-logsumexp(lp))


def cdf_integral(v,a,b):
    c=np.clip(v,0,1)
    return c*betainc(a,b,c)-a/(a+b)*betainc(a+1,b,c)+np.maximum(v-1,0)


def pass_cost_scores(state,planner,target=.8,setup=.02):
    a,b=beta_parameters(state.features,planner)
    p=planning_posterior(state,planner)
    current=(state.score.lower_prediction-state.censor_or_event)/state.score.scale
    den=np.maximum(betainc(a,b,np.clip(current,0,1)),1e-300)
    pass_probability=np.minimum(1,betainc(a,b,np.full_like(a,target))/den)
    mean_duration=state.score.scale*(cdf_integral(current,a,b)-cdf_integral(np.full_like(a,target),a,b))/den
    return (p@pass_probability)/np.maximum(p@np.maximum(mean_duration,0)+setup,1e-12)


def conditional_planning_lifetimes(state,planner,rng,draws=12):
    """Conditional posterior predictive samples, NOT evaluator lifetimes."""
    a,b=beta_parameters(state.features,planner)
    post=planning_posterior(state,planner)
    latent=(rng.random(draws)>=post[0]).astype(int)
    aa,bb=a[latent],b[latent]
    current=(state.score.lower_prediction-state.censor_or_event)/state.score.scale
    cap=betainc(aa,bb,np.clip(current,0,1))
    scores=betaincinv(aa,bb,np.clip(rng.random((draws,len(current)))*cap,1e-14,1-1e-14))
    lifetimes=state.score.lower_prediction-scores*state.score.scale
    lifetimes[:,state.failed]=state.censor_or_event[state.failed]
    return lifetimes


def _clone_state(state):
    return ObservationState(state.score,state.features.copy(),state.censor_or_event.copy(),state.failed.copy(),state.cost,state.queries)


def _simulate_action(state,lives,index,duration,setup):
    old=state.censor_or_event[index]
    end=min(old+duration,lives[index])
    state.cost+=max(0.,end-old)+setup
    state.censor_or_event[index]=end
    state.failed[index]=lives[index]<=old+duration
    state.queries+=1


def _rank_rollout(state,lives,action,budget,setup,target,alpha):
    s=_clone_state(state)
    _simulate_action(s,lives,action[0],action[1],setup)
    while True:
        gate=feasibility(s,budget-s.cost,target,alpha,setup)
        if gate["reason"]!="potentially_feasible":
            return gate["reason"]=="target_reached",s.cost
        required=np.maximum((s.upper_scores-target)*s.score.scale,0)
        ids=np.flatnonzero(~s.failed & (required>1e-12))
        index=int(ids[np.argmin(required[ids])])
        duration=float(required[index])
        _simulate_action(s,lives,index,duration,setup)


def vectorized_rank_rollouts(state,lifetimes,candidates,budget,setup,target,alpha):
    """The same observed-state rank policy batched over actions and draws.

    Each hypothetical branch sees its own outcomes only when an observation
    is made. Vectorization changes neither the actions nor the information.
    """
    draws=len(lifetimes);count=len(candidates)*draws;n=len(state.failed)
    observed=np.tile(state.censor_or_event,(count,1))
    failed=np.tile(state.failed,(count,1))
    simulated=np.tile(lifetimes,(len(candidates),1))
    cost=np.full(count,state.cost,dtype=float);queries=np.full(count,state.queries,dtype=int)
    all_ids=np.arange(count)
    index=np.repeat([a[0] for a in candidates],draws)
    duration=np.repeat([a[1] for a in candidates],draws)
    old=observed[all_ids,index]
    end=np.minimum(old+duration,simulated[all_ids,index])
    cost+=np.maximum(end-old,0)+setup;queries+=1
    observed[all_ids,index]=end
    failed[all_ids,index]=simulated[all_ids,index]<=old+duration
    rank=conformal_rank(n,alpha)
    if rank>n:raise ValueError("Finite conformal order statistic required")
    upper=np.maximum((state.score.lower_prediction-observed)/state.score.scale,0)
    passed=upper<=target+1e-12
    need0=np.maximum(0,rank-passed.sum(axis=1))
    eligible=(~failed)&(~passed)
    required=np.maximum((upper-target)*state.score.scale,0)
    # Under individual-duration accounting, a target observation does not
    # change another subject's required duration. Rank-cost therefore has a
    # fixed continuation order. Prefix outcomes implement the same adaptive
    # stopping rule without inspecting an unobserved suffix for decisions.
    order=np.argsort(np.where(eligible,required,np.inf),axis=1,kind="stable")
    ordered_eligible=np.take_along_axis(eligible,order,axis=1)
    planned=np.take_along_axis(required,order,axis=1)
    old=np.take_along_axis(observed,order,axis=1)
    life=np.take_along_axis(simulated,order,axis=1)
    future_pass=ordered_eligible&(life>=old+planned)
    actual=np.where(ordered_eligible,np.maximum(np.minimum(planned,life-old),0)+setup,0)
    worst=np.where(ordered_eligible,planned+setup,0)
    zero=np.zeros((count,1))
    actual_prefix=np.concatenate([zero,np.cumsum(actual,axis=1)],axis=1)
    pass_prefix=np.concatenate([zero,np.cumsum(future_pass,axis=1)],axis=1).astype(int)
    worst_prefix=np.concatenate([zero,np.cumsum(worst,axis=1)],axis=1)
    need=np.maximum(0,need0[:,None]-pass_prefix)
    j=np.arange(n+1)[None,:]
    end_index=np.minimum(j+need,n)
    lower=np.take_along_axis(worst_prefix,end_index,axis=1)-worst_prefix
    remaining=budget-cost[:,None]-actual_prefix
    possible=(eligible.sum(axis=1)[:,None]-j>=need)&(CONFIG["max_queries"]-queries[:,None]-j>=need)&(lower<=remaining+1e-12)
    reached=need==0
    stop=reached|(~possible)
    first=np.argmax(stop,axis=1)
    success=reached[all_ids,first]
    final_cost=cost+actual_prefix[all_ids,first]
    return success.reshape(len(candidates),draws),final_cost.reshape(len(candidates),draws)


def choose_action(state,remaining,policy,planner,rng,target=.8,alpha=.1,setup=.02):
    required=np.maximum((state.upper_scores-target)*state.score.scale,0)
    eligible=np.flatnonzero(~state.failed & (required>1e-12))
    affordable=eligible[required[eligible]+setup<=remaining+1e-12]
    if not len(affordable):
        return None
    cheapest=int(affordable[np.argmin(required[affordable])])
    if policy=="random":
        index=int(rng.choice(affordable));return index,float(required[index]),"target"
    if policy=="rank_cost":
        return cheapest,float(required[cheapest]),"target"
    scores=pass_cost_scores(state,planner,target,setup)
    greedy=int(affordable[np.argmax(scores[affordable])])
    if policy=="expected_pass_per_cost":
        return greedy,float(required[greedy]),"target"
    if policy!="diagnostic_rollout":
        raise ValueError("Unknown policy")
    candidates=[]
    for index in affordable[np.argsort(required[affordable])[:3]].tolist()+[greedy]:
        item=(int(index),float(required[index]),"target")
        if item[:2] not in [c[:2] for c in candidates]:candidates.append(item)
    a,b=beta_parameters(state.features,planner)
    current=(state.score.lower_prediction-state.censor_or_event)/state.score.scale
    duration=CONFIG["diagnostic_duration"]
    den=np.maximum(betainc(a,b,np.clip(current,0,1)),1e-300)
    future=current-duration/state.score.scale
    survival=betainc(a,b,np.clip(future,0,1))/den
    disagreement=np.abs(survival[0]-survival[1])
    alive_passed=np.flatnonzero(~state.failed & (required<=1e-12))
    lb=feasibility(state,remaining,target,alpha,setup)["lower_cost"]
    if len(alive_passed) and duration+setup+lb<=remaining+1e-12:
        index=int(alive_passed[np.argmax(disagreement[alive_passed])])
        candidates.append((index,duration,"already_passed_diagnostic"))
    for index in [greedy,cheapest]:
        partial=min(duration,float(required[index])*.5)
        if partial>1e-8 and partial+setup+lb<=remaining+1e-12:
            candidates.append((index,partial,"partial_diagnostic"))
    candidates=candidates[:CONFIG["max_rollout_candidates"]]
    lives=conditional_planning_lifetimes(state,planner,rng,CONFIG["planning_draws"])
    success,cost=vectorized_rank_rollouts(state,lives,candidates,state.cost+remaining,setup,target,alpha)
    evaluated=[(int(success[i].sum()),-float(cost[i].mean()),candidate) for i,candidate in enumerate(candidates)]
    # Fixed common random numbers across actions; target success first, cost
    # second. A finite Monte Carlo rollout is a heuristic, not a safety test.
    return max(evaluated,key=lambda row:(row[0],row[1]))[2]


def run_acquisition(oracle,budget,policy,planner,seed,target=.8,alpha=.1):
    rng=np.random.default_rng(seed);s=oracle.state
    initial_q=upper_quantile(s.upper_scores,alpha)
    diagnostics=0;passed_diagnostics=0;monotone=True;rows=[]
    started=perf_counter()
    while True:
        gate=feasibility(s,budget-s.cost,target,alpha,oracle.setup)
        if gate["reason"]!="potentially_feasible":break
        begin=perf_counter();action=choose_action(s,budget-s.cost,policy,planner,rng,target,alpha,oracle.setup)
        selector_seconds=perf_counter()-begin
        if action is None:
            gate={"reason":"no_affordable_action","needed":gate["needed"],"lower_cost":gate["lower_cost"]};break
        index,duration,kind=action
        before=s.upper_scores.copy()
        spent=oracle.observe(index,duration,budget)
        monotone=monotone and bool(np.all(s.upper_scores<=before+1e-12))
        diagnostics+=int(kind!="target");passed_diagnostics+=int(kind=="already_passed_diagnostic")
        rows.append({"query":s.queries,"index":index,"planned_duration":duration,"actual_cost":spent,"kind":kind,
            "cumulative_cost":s.cost,"quantile":upper_quantile(s.upper_scores,alpha),"selector_seconds":selector_seconds})
    q=upper_quantile(s.upper_scores,alpha);success=q<=target+1e-12
    result={"initial_q":initial_q,"final_q":q,"target_success":int(success),"cost":s.cost,"queries":s.queries,
        "first_hit_cost":s.cost if success else None,"first_hit_query":s.queries if success else None,
        "restricted_cost_to_target":s.cost if success else budget,"stop_reason":gate["reason"],
        "terminal_lower_cost":gate["lower_cost"],"diagnostic_queries":diagnostics,"already_passed_diagnostics":passed_diagnostics,
        "monotone_scores":monotone,"policy_cpu_seconds":perf_counter()-started,
        "selection_cpu_seconds":sum(r["selector_seconds"] for r in rows)}
    return result,rows


def embedded_diagnostic_toy():
    """n=39, k=36: 35 passed, two fixed failures, two unresolved candidates.

    D is ALREADY passed. The toy is a planning counterexample, not an
    exchangeable coverage experiment. Uniform-midpoint primary probabilities
    are exact for the listed grid-aligned thresholds.
    """
    rows=[];setup=.01;budget=1.25
    for cap in [0.,.05,.10,.15,.20,.23,.25,.5,.9]:
        success=[];cost=[]
        for latent,(lo,hi) in enumerate([(.1,.2),(.8,.9)]):
            for life in lo+(np.arange(500)+.5)/500*(hi-lo):
                if cap:
                    observed=min(cap,life);failed=life<=cap;spent=observed+setup
                    if failed:p0=1. if life<.5 else 0.
                    else:
                        pslow=np.clip((.2-cap)/.1,0,1);pfast=np.clip((.9-cap)/.1,0,1)
                        p0=pslow/(pslow+pfast)
                else:
                    p0=.5;spent=0.
                chosen=0 if p0>=.5 else 1
                lives=[2.,.9] if latent==0 else [.9,2.]
                duration=min(1.,max(0.,budget-spent-setup))
                if duration>0:
                    spent+=min(duration,lives[chosen])+setup
                success.append(int(duration>=1-1e-12 and lives[chosen]>=1))
                cost.append(spent)
        rows.append({"diagnostic_cap":cap,"target_success_probability":float(np.mean(success)),
            "expected_actual_cost":float(np.mean(cost)),"max_actual_cost":float(np.max(cost))})
    return {"n_calibration":39,"rank":36,"already_passed_count_including_D":35,
        "fixed_high_failures":2,"unresolved_target_candidates":2,"target":.5,"budget":budget,
        "setup":setup,"rows":rows,"interpretation":"A short already-passed diagnostic can improve success from .5 to 1 in this declared correlated planning toy; it is not marginal coverage evidence or proof that rollout wins in the larger cohort experiment."}


def _write_csv(path,rows):
    with Path(path).open("w",newline="") as handle:
        w=csv.DictWriter(handle,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def paired_summary(rows,baseline="rank_cost"):
    out=[]
    for planner in CONFIG["planners"]:
        for budget in CONFIG["budgets"]:
            base={(r["data_seed"],r["trial"]):r for r in rows if r["planner"]==planner and r["budget"]==budget and r["policy"]==baseline}
            for policy in CONFIG["policies"]:
                rr=[r for r in rows if r["planner"]==planner and r["budget"]==budget and r["policy"]==policy]
                delta=np.array([r["target_success"]-base[(r["data_seed"],r["trial"])]["target_success"] for r in rr],float)
                costs=np.array([r["restricted_cost_to_target"]-base[(r["data_seed"],r["trial"])]["restricted_cost_to_target"] for r in rr])
                # Cohorts are the resampling unit; paired policy and budget
                # rows from one cohort are never treated as independent.
                rng=np.random.default_rng(78231)
                idx=rng.integers(len(rr),size=(1500,len(rr)))
                out.append({"planner":planner,"budget":budget,"policy":policy,"baseline":baseline,
                    "cohorts":len(rr),"success_difference":float(delta.mean()),
                    "paired_bootstrap_95":np.quantile(delta[idx].mean(axis=1),[.025,.975]).tolist(),
                    "restricted_cost_difference":float(costs.mean()),
                    "restricted_cost_paired_bootstrap_95":np.quantile(costs[idx].mean(axis=1),[.025,.975]).tolist(),
                    "discordant_wins":int((delta>0).sum()),"discordant_losses":int((delta<0).sum())})
    return out


def run_experiment(output_dir:Path,seeds:list[int])->dict:
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    started=perf_counter();rows=[];query_rows=[];full=[]
    checks={"dominance_violations":0,"budget_violations":0,"nonmonotone_paths":0,
        "pathwise_coverage_inclusion_violations":0,"feasibility_false_impossibilities":0,
        "first_hit_not_stopped":0,"changed_plan_rejected":False}
    probe=PassiveTaskOracle([2.],[1.],[1],FrozenScore(np.array([3.]),np.ones(1)))
    try:probe.observe(0,.1,1.,plan_id="intervention")
    except ValueError:checks["changed_plan_rejected"]=True
    for seed in seeds:
        rng=np.random.default_rng(seed+90109);replay=[]
        for trial in range(CONFIG["cohorts_per_seed"]):
            n=39;latent=int(rng.integers(2));features=rng.choice([-1,1],n+1)
            aa,bb=beta_parameters(features,"correct")
            complete=rng.beta(aa[latent],bb[latent]);lower=3.+.2*features
            lives=lower-complete;follow=lower[:n]-rng.uniform(.7,1.15,n)
            score=FrozenScore(lower[:n],np.ones(n),predictor_version="frozen_v2",cohort_id=f"{seed}-{trial}")
            complete_q=upper_quantile(complete[:n],.1);full_covered=complete[n]<=complete_q
            full.append({"data_seed":seed,"trial":trial,"latent_evaluator_only":latent,
                "complete_q":complete_q,"test_score":float(complete[n]),"full_covered":int(full_covered),
                "full_target_attainable":int(complete_q<=.8+1e-12)})
            replay.append({"features":features,"complete_scores":complete,"lower":lower,"lifetimes":lives,"followup":follow})
            for planner in CONFIG["planners"]:
                for budget in CONFIG["budgets"]:
                    for pi,policy in enumerate(CONFIG["policies"]):
                        oracle=PassiveTaskOracle(lives[:n],follow,features[:n],score)
                        observed,queries=run_acquisition(oracle,budget,policy,planner,seed*1000000+trial*100+pi)
                        covered=complete[n]<=observed["final_q"]
                        checks["dominance_violations"]+=int(np.any(oracle.state.upper_scores<complete[:n]-1e-12))
                        checks["budget_violations"]+=int(oracle.state.cost>budget+1e-10)
                        checks["nonmonotone_paths"]+=int(not observed["monotone_scores"])
                        checks["pathwise_coverage_inclusion_violations"]+=int(full_covered and not covered)
                        checks["first_hit_not_stopped"]+=int(any(q["quantile"]<=.8+1e-12 for q in queries[:-1]))
                        if observed["stop_reason"]=="irreversible_failures" and complete_q<=.8+1e-12:
                            checks["feasibility_false_impossibilities"]+=1
                        common={"data_seed":seed,"trial":trial,"planner":planner,"budget":budget,"policy":policy}
                        rows.append({**common,**observed,"covered":int(covered),"complete_q":complete_q,
                            "full_target_attainable":int(complete_q<=.8+1e-12),"test_score":float(complete[n])})
                        query_rows.extend({**common,**q} for q in queries)
        np.savez_compressed(output_dir/f"evaluation_only_replay_{seed}.npz",**{k:np.asarray([v[k] for v in replay]) for k in replay[0]})
    _write_csv(output_dir/"cohort_trials.csv",rows);_write_csv(output_dir/"query_traces.csv",query_rows);_write_csv(output_dir/"full_reference.csv",full)
    summaries=[]
    for planner in CONFIG["planners"]:
        for budget in CONFIG["budgets"]:
            for policy in CONFIG["policies"]:
                rr=[r for r in rows if r["planner"]==planner and r["budget"]==budget and r["policy"]==policy]
                n=len(rr);success=sum(r["target_success"] for r in rr);coverage=sum(r["covered"] for r in rr)
                reasons={name:sum(r["stop_reason"]==name for r in rr) for name in sorted({r["stop_reason"] for r in rr})}
                hit=[r["first_hit_cost"] for r in rr if r["target_success"]]
                summaries.append({"planner":planner,"budget":budget,"policy":policy,"cohorts":n,
                    "success_count":success,"success_rate":success/n,"success_wilson_95":wilson_interval(success,n),
                    "coverage_count":coverage,"coverage":coverage/n,"coverage_wilson_95":wilson_interval(coverage,n),
                    "mean_actual_cost":float(np.mean([r["cost"] for r in rr])),
                    "mean_first_hit_cost_among_successes":float(np.mean(hit)) if hit else None,
                    "mean_restricted_cost_to_target":float(np.mean([r["restricted_cost_to_target"] for r in rr])),
                    "mean_queries":float(np.mean([r["queries"] for r in rr])),
                    "diagnostic_queries":sum(r["diagnostic_queries"] for r in rr),
                    "already_passed_diagnostics":sum(r["already_passed_diagnostics"] for r in rr),
                    "mean_policy_cpu_seconds":float(np.mean([r["policy_cpu_seconds"] for r in rr])),"stop_reasons":reasons})
    result={"module":"uq_v2","status":"completed","config":CONFIG,"data_seeds":seeds,
        "results":summaries,"paired_comparisons":paired_summary(rows),"checks":checks,
        "full_reference":{"cohorts":len(full),"coverage":float(np.mean([r["full_covered"] for r in full])),
            "coverage_wilson_95":wilson_interval(sum(r["full_covered"] for r in full),len(full)),
            "target_attainable_count":sum(r["full_target_attainable"] for r in full),"theoretical_marginal_coverage":.9},
        "embedded_diagnostic_toy":embedded_diagnostic_toy(),
        "scope":[f"{len(full)} independent exchangeable cohorts with n=39 calibration and one held-out test score; repeated planners, budgets and policies share each cohort.",
            "The planning model uses only current revealed events/survival; its misspecified variant removes the shared latent effect.",
            "Coverage follows the pathwise dominance contract with a frozen score/origin/cohort/future plan; changing future operation invalidates this declared task.",
            "The 12-draw one-step lookahead with rank-cost continuation is a heuristic, not an optimal policy or a safe performance improvement test.",
            "Budget includes actual followup plus setup. CPU selection overhead is measured separately and is not claimed to be fleet followup time.",
            "The diagnostic toy is an explicit planning counterexample, not an additional independent coverage trial.",
            "No survival neural network is trained in this module. This experiment improves the decision layer for a frozen predictor."],
        "elapsed_seconds":perf_counter()-started}
    (output_dir/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,default=Path("results/v2/uq"));p.add_argument("--seeds",type=int,nargs="+",default=[101,202,303])
    args=p.parse_args();r=run_experiment(args.output,args.seeds)
    print(json.dumps({"checks":r["checks"],"results":r["results"],"seconds":r["elapsed_seconds"]},indent=2))
