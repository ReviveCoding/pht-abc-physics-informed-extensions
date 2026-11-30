"""Fixed-origin censored-score calibration and passive acquisition pilot.

Coverage experiments use exchangeable calibration/test pairs. The diagnostic
D/A/B toy is a separate correlated planning example, not coverage evidence.
The planning policy never receives hidden lifetimes or the test outcome.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import betainc, betaln, logsumexp


CONFIG = {"trials_per_seed":400,"n_calibration":39,"alpha":0.1,
          "budgets":[0.0,3.0,6.0,9.0],"target_quantile":0.8,
          "min_query_duration":0.01,"max_queries":128,
          "initial_score_upper_range":[0.7,1.15],
          "physics_planning_model":"known two-state shared-latent survival mixture",
          "budget_unit":"sum of additional individual follow-up durations, not wall-clock time"}


def conformal_rank(n, alpha):
    if n < 0 or not 0 < alpha < 1:
        raise ValueError("Require n>=0 and 0<alpha<1")
    return int(math.ceil((n+1)*(1-alpha)))


def upper_quantile(values, alpha):
    values=np.asarray(values,float)
    k=conformal_rank(len(values),alpha)
    return float("inf") if k>len(values) else float(np.partition(values,k-1)[k-1])


@dataclass(frozen=True)
class FrozenScore:
    lower_prediction: np.ndarray
    scale: np.ndarray
    predictor_version: str="fixed-v1"
    score_version: str="positive-part-v1"
    origin: float=0.0
    cohort_id: str="fixed-cohort"

    def __post_init__(self):
        lower=np.array(self.lower_prediction,float,copy=True)
        scale=np.array(self.scale,float,copy=True)
        if lower.shape!=scale.shape or np.any(scale<=0) or not np.all(np.isfinite(lower)) or not np.all(np.isfinite(scale)):
            raise ValueError("Finite matching arrays and strictly positive scale required")
        lower.flags.writeable=False;scale.flags.writeable=False
        object.__setattr__(self,"lower_prediction",lower)
        object.__setattr__(self,"scale",scale)

    @property
    def token(self):
        metadata=f"{self.predictor_version}|{self.score_version}|{self.origin}|{self.cohort_id}".encode()
        return hashlib.sha256(metadata+self.lower_prediction.tobytes()+self.scale.tobytes()).hexdigest()

    def evaluate(self, observed_event_or_censor_time):
        return np.maximum((self.lower_prediction-np.asarray(observed_event_or_censor_time))/self.scale,0)

    def assert_compatible(self, predictor_version, origin, cohort_id, score_version=None):
        score_version=self.score_version if score_version is None else score_version
        if (predictor_version,score_version,origin,cohort_id)!=(self.predictor_version,self.score_version,self.origin,self.cohort_id):
            raise ValueError("Score predictor, origin, and cohort must remain frozen")


@dataclass
class ObservationState:
    score: FrozenScore
    features: np.ndarray
    censor_or_event: np.ndarray
    failed: np.ndarray
    cost: float=0.0
    queries: int=0

    @property
    def upper_scores(self):
        return self.score.evaluate(self.censor_or_event)


class PassiveRevealOracle:
    """Evaluation oracle with a public observed state and private lifetimes."""
    def __init__(self, lifetimes, initial_followup, features, score):
        self._lifetimes=np.asarray(lifetimes,float).copy()
        followup=np.asarray(initial_followup,float)
        if self._lifetimes.shape!=followup.shape or np.any(self._lifetimes<0) or np.any(followup<0):
            raise ValueError("Invalid lifetimes/followup")
        self.state=ObservationState(score,np.asarray(features).copy(),
            np.minimum(self._lifetimes,followup), self._lifetimes<=followup)
        self._token=score.token

    def observe(self,index,duration,budget,*,predictor_version=None,score_version=None,origin=None,cohort_id=None):
        state=self.state
        state.score.assert_compatible(
            state.score.predictor_version if predictor_version is None else predictor_version,
            state.score.origin if origin is None else origin,
            state.score.cohort_id if cohort_id is None else cohort_id,
            score_version=score_version)
        if state.score.token!=self._token:
            raise ValueError("The scoring snapshot changed")
        if duration<=0 or duration>budget-state.cost+1e-10 or state.failed[index]:
            raise ValueError("Invalid passive observation or exceeded budget")
        old=state.censor_or_event[index]
        end=min(old+duration,self._lifetimes[index])
        spent=max(0.0,end-old)
        state.censor_or_event[index]=end
        state.failed[index]=self._lifetimes[index]<=old+duration
        state.cost+=spent;state.queries+=1
        return spent


def _beta_parameters(features):
    x=np.asarray(features)
    slow=np.stack([x>0,x<0])
    return np.where(slow,2.0,4.0),np.where(slow,8.0,4.0)


def _cdf_integral(v,a,b):
    clipped=np.clip(v,0,1)
    return clipped*betainc(a,b,clipped)-a/(a+b)*betainc(a+1,b,clipped)+np.maximum(v-1,0)


def latent_posterior(state):
    """Uses only revealed failures and survivals; evaluates each datum once."""
    a,b=_beta_parameters(state.features)
    s=(state.score.lower_prediction-state.censor_or_event)/state.score.scale
    clipped=np.clip(s,1e-12,1-1e-12)
    log_pdf=(a-1)*np.log(clipped)+(b-1)*np.log1p(-clipped)-betaln(a,b)-np.log(state.score.scale)
    cdf=betainc(a,b,np.clip(s,0,1))
    log_cdf=np.log(np.maximum(cdf,1e-300))
    logp=np.sum(np.where(state.failed[None,:],log_pdf,log_cdf),axis=1)-math.log(2)
    return np.exp(logp-logsumexp(logp))


def choose_observation(state, remaining, policy, rng, target=0.8, alpha=0.1):
    """Returns index and planned duration using ONLY ObservationState.

    Reaching the primary target is never undone by passive observation. Once
    it has been reached, the same remaining budget improves a lower quantile
    target. This preserves achieved primary success while pursuing secondary
    sharpness. This is a heuristic acquisition policy, not a globally optimal
    continuous-time policy.
    """
    if remaining<CONFIG["min_query_duration"] or state.queries>=CONFIG["max_queries"]:
        return None
    upper=state.upper_scores
    q=upper_quantile(upper,alpha)
    work_target=target if q>target+1e-12 else max(0.0,q-0.04)
    required=np.maximum((upper-work_target)*state.score.scale,0)
    eligible=(~state.failed)&(required>1e-10)
    ids=np.flatnonzero(eligible)
    if len(ids)==0:
        return None
    if policy=="random":
        index=int(rng.choice(ids))
    elif policy=="rank_cost":
        index=int(ids[np.argmin(required[ids])])
    elif policy=="adaptive_survival":
        posterior=latent_posterior(state)
        a,b=_beta_parameters(state.features)
        current_s=(state.score.lower_prediction-state.censor_or_event)/state.score.scale
        denominator=np.maximum(betainc(a,b,np.clip(current_s,0,1)),1e-300)
        p_pass=betainc(a,b,np.full_like(a,work_target))/denominator
        p_pass=np.minimum(p_pass,1)
        expected_cost=state.score.scale*(
            _cdf_integral(current_s,a,b)-_cdf_integral(np.full_like(a,work_target),a,b)
        )/denominator
        score=(posterior@p_pass)/np.maximum(posterior@expected_cost,1e-10)
        index=int(ids[np.argmax(score[ids])])
    else:
        raise ValueError("Unknown acquisition policy")
    duration=min(max(required[index],CONFIG["min_query_duration"]),remaining)
    return index,float(duration)


def run_acquisition(oracle,budget,policy,seed,alpha=0.1,target=0.8):
    rng=np.random.default_rng(seed)
    initial=oracle.state.upper_scores.copy()
    monotone=True
    while True:
        action=choose_observation(oracle.state,budget-oracle.state.cost,policy,rng,target,alpha)
        if action is None:
            break
        before=oracle.state.upper_scores.copy()
        oracle.observe(*action,budget=budget)
        monotone=monotone and bool(np.all(oracle.state.upper_scores<=before+1e-12))
    return {"initial_q":upper_quantile(initial,alpha),
            "final_q":upper_quantile(oracle.state.upper_scores,alpha),
            "cost":oracle.state.cost,"queries":oracle.state.queries,
            "monotone_scores":monotone,"query_cap_reached":oracle.state.queries>=CONFIG["max_queries"]}


def _duration_value(cap, until_failure=False):
    """Exact primary probabilities on the declared grid; midpoint integration
    for continuous uniform follow-up costs and terminal positive-part scores.
    Primary optimum over this toy policy class has cap in [0.2,0.25].
    """
    nq=1000
    records=[]
    for latent,(lo,hi) in enumerate([(0.1,0.2),(0.8,0.9)]):
        d_lives=lo+(np.arange(nq)+0.5)/nq*(hi-lo)
        for d_life in d_lives:
            observed_d=d_life if until_failure else min(cap,d_life)
            failed=until_failure or d_life<=cap
            if failed:
                p0=1.0 if d_life<0.5 else 0.0
            else:
                s0=np.clip((0.2-cap)/0.1,0,1)
                s1=np.clip((0.9-cap)/0.1,0,1)
                p0=float(s0/(s0+s1))
            choice=0 if p0>=0.5 else 1 # A or B
            lives=np.array([2.0,0.9]) if latent==0 else np.array([0.9,2.0])
            followup=np.zeros(2)
            budget=max(0.0,1.25-observed_d)
            planned=min(1.0,budget)
            followup[choice]=min(planned,lives[choice])
            spent=followup[choice]
            # Secondary use of any remaining effort, never changing a success.
            other=1-choice
            if followup[choice]<1-1e-12 and budget-spent>1e-12:
                followup[other]=min(budget-spent,1.0,lives[other])
                spent+=followup[other]
            q=float(min(max(1-observed_d,0),max(1-followup[0],0),max(1-followup[1],0)))
            records.append((q<=1e-12,q,observed_d+spent))
    arr=np.asarray(records,float)
    return {"cap":"until_failure" if until_failure else float(cap),
            "success_probability":float(arr[:,0].mean()),
            "expected_terminal_quantile":float(arr[:,1].mean()),
            "expected_cost":float(arr[:,2].mean()),
            "max_cost":float(arr[:,2].max())}


def duration_toy():
    rows=[_duration_value(cap) for cap in [0.0,0.05,0.1,0.15,0.2,0.25,0.5,0.8,1.0]]
    rows.append(_duration_value(1.0,True))
    # Primary success, then quantile, then cost only to break remaining ties.
    best=min(rows,key=lambda r:(-round(r["success_probability"],12),round(r["expected_terminal_quantile"],12),r["expected_cost"]))
    return {"rows":rows,"selected_cap":best["cap"],
            "policy_class":"observe D until cap/failure, update exact latent posterior, choose A/B, use remaining budget passively",
            "analytical_optimal_success":1.0,
            "optimal_cap_interval":[0.2,0.25],
            "minimum_expected_cost_at_optimal_success":1.175,
            "quadrature":"1000 uniform midpoints per latent state; grid-aligned primary probabilities are exact"}


def wilson_interval(successes,n,level_z=1.959963984540054):
    if n<=0: raise ValueError("Positive denominator required")
    p=successes/n;z2=level_z**2;den=1+z2/n
    center=(p+z2/(2*n))/den
    width=level_z*math.sqrt(p*(1-p)/n+z2/(4*n*n))/den
    return [center-width,center+width]


def _contract_checks():
    score=FrozenScore(np.array([3.0]),np.array([1.0]))
    oracle=PassiveRevealOracle(np.array([2.5]),np.array([1.0]),np.array([1]),score)
    origin_rejected=False;version_rejected=False;score_version_rejected=False;bad_scale_rejected=False
    try: oracle.observe(0,0.1,1.0,origin=1.0)
    except ValueError: origin_rejected=True
    try: oracle.observe(0,0.1,1.0,predictor_version="updated")
    except ValueError: version_rejected=True
    try: oracle.observe(0,0.1,1.0,score_version="updated")
    except ValueError: score_version_rejected=True
    try: FrozenScore(np.array([3.0]),np.array([0.0]))
    except ValueError: bad_scale_rejected=True
    return {"changed_origin_rejected":origin_rejected,"changed_predictor_rejected":version_rejected,
            "changed_score_version_rejected":score_version_rejected,
            "zero_scale_rejected":bad_scale_rejected,
            "rank_gt_n_returns_positive_infinity":math.isinf(upper_quantile([0.2,0.3],0.1))}


def run_experiment(output_dir:Path,seeds:list[int])->dict:
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    t0=perf_counter();rows=[];full_score_rows=[]
    checks={"dominance_violations":0,"budget_violations":0,"nonmonotone_score_paths":0,
            "pathwise_event_inclusion_violations":0,**_contract_checks()}
    policies=["random","rank_cost","adaptive_survival"]
    for seed in seeds:
        rng=np.random.default_rng(seed+50101)
        replay=[]
        for trial in range(CONFIG["trials_per_seed"]):
            n=CONFIG["n_calibration"]
            latent=int(rng.integers(0,2))
            feature=rng.choice([-1,1],n+1)
            a,b=_beta_parameters(feature)
            full_scores=rng.beta(a[latent],b[latent])
            lower=3.0+0.2*feature
            lifetime=lower-full_scores
            upper_initial=rng.uniform(*CONFIG["initial_score_upper_range"],n)
            initial_followup=lower[:n]-upper_initial
            replay.append({"latent":latent,"features":feature.copy(),"full_scores":full_scores.copy(),
                           "lower_prediction":lower.copy(),"lifetimes":lifetime.copy(),
                           "initial_followup":initial_followup.copy()})
            score=FrozenScore(lower[:n],np.ones(n),cohort_id=f"{seed}-{trial}")
            full_q=upper_quantile(full_scores[:n],CONFIG["alpha"])
            full_covered=bool(full_scores[n]<=full_q)
            full_score_rows.append({"seed":seed,"trial":trial,"latent":latent,
                                    "full_q":full_q,"test_score":float(full_scores[n]),"covered":int(full_covered)})
            for budget in CONFIG["budgets"]:
                for pidx,policy in enumerate(policies):
                    oracle=PassiveRevealOracle(lifetime[:n],initial_followup,feature[:n],score)
                    observed=run_acquisition(oracle,budget,policy,seed*100000+trial*10+pidx,
                        alpha=CONFIG["alpha"],target=CONFIG["target_quantile"])
                    q=observed["final_q"]
                    covered=bool(full_scores[n]<=q)
                    checks["dominance_violations"]+=int(np.any(oracle.state.upper_scores<full_scores[:n]-1e-12))
                    checks["budget_violations"]+=int(observed["cost"]>budget+1e-10)
                    checks["nonmonotone_score_paths"]+=int(not observed["monotone_scores"])
                    checks["pathwise_event_inclusion_violations"]+=int(full_covered and not covered)
                    rows.append({"seed":seed,"trial":trial,"policy":policy,"budget":budget,
                                 "target_success":int(q<=CONFIG["target_quantile"]+1e-12),
                                 "covered":int(covered),"full_information_q":full_q,
                                 "quantile_excess":q-full_q,**observed})
        np.savez_compressed(output_dir/f"uq_evaluation_only_replay_seed{seed}.npz",
                            **{key:np.asarray([trial[key] for trial in replay]) for key in replay[0]})
    for name,records in [("uq_coverage_trials.csv",rows),("uq_full_score_reference.csv",full_score_rows)]:
        with (output_dir/name).open("w",newline="") as fh:
            writer=csv.DictWriter(fh,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    summary=[]
    for budget in CONFIG["budgets"]:
        for policy in policies:
            selected=[r for r in rows if r["budget"]==budget and r["policy"]==policy]
            n=len(selected);covered=sum(r["covered"] for r in selected);success=sum(r["target_success"] for r in selected)
            summary.append({"policy":policy,"budget":budget,"trials":n,
                            "coverage_count":covered,"coverage":covered/n,
                            "coverage_wilson_95":wilson_interval(covered,n),
                            "target_success_count":success,"target_success_rate":success/n,
                            "target_success_wilson_95":wilson_interval(success,n),
                            "mean_final_quantile":float(np.mean([r["final_q"] for r in selected])),
                            "mean_quantile_excess_over_full_information":float(np.mean([r["quantile_excess"] for r in selected])),
                            "mean_cost":float(np.mean([r["cost"] for r in selected])),
                            "mean_queries":float(np.mean([r["queries"] for r in selected])),
                            "query_cap_reached_count":sum(r["query_cap_reached"] for r in selected)})
    full_n=len(full_score_rows);full_covered=sum(r["covered"] for r in full_score_rows)
    result={"module":"uq","status":"completed","config":CONFIG,"seeds":list(seeds),
            "scope":"synthetic exchangeable-cohort replay; fixed origin and scoring snapshot; known correlated survival planner",
            "coverage_results":summary,
            "full_information_reference":{"trials":full_n,"coverage_count":full_covered,
                "coverage":full_covered/full_n,"coverage_wilson_95":wilson_interval(full_covered,full_n),
                "theoretical_marginal_coverage":conformal_rank(CONFIG["n_calibration"],CONFIG["alpha"])/(CONFIG["n_calibration"]+1)},
            "checks":checks,"duration_toy":duration_toy(),"elapsed_seconds":perf_counter()-t0,
            "limitations":["The acquisition planner uses a known two-state survival model; no new survival neural network is trained in this module.",
                "Coverage is marginal for a fixed test prediction origin, simultaneous over passive calibration observation times; not conditional on test survival or future dynamically updated RUL predictions.",
                "The D/A/B duration toy is not the exchangeability-based coverage experiment.",
                "Policy scores are myopic expected-pass-per-cost after posterior updating; global optimality is claimed only within the explicit small toy policy class.",
                "The budget sums individual follow-up time; no wall-clock or parallel fleet observation claim.",
                "All reported lifetime results are synthetic, with hidden full lifetimes used only by the reveal oracle and evaluator."]}
    (output_dir/"uq_summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--output",type=Path,default=Path("results"));parser.add_argument("--seeds",nargs="+",type=int,default=[11,29,47])
    args=parser.parse_args();print(json.dumps(run_experiment(args.output,args.seeds),indent=2,allow_nan=False))
