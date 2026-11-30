"""Finite frozen model families with passive, fixed-origin lifetime calibration.

The policy receives predictions and observed lower bounds only. Complete
lifetimes enter the reveal oracle and the post-hoc evaluator, never selection.
All models use the same target and operating plan. Signed scores are retained.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from pht_abc_pinn.nn import MLP
from pht_abc_pinn.uq import conformal_rank, upper_quantile, wilson_interval
from pht_abc_pinn_v2.pht import (
    NeuralClock, generate_data, nominal_clock, fit_parametric_clock, physical_predict,
)


CONFIG = {
    "cohorts_per_seed_and_condition": 40, "n_calibration": 39, "alpha": .1,
    "required_horizon": 10., "absolute_budgets": [0., 10., 40.],
    "setup_cost": .02, "max_queries": 128, "scale_fit_units": 240,
    "development_selection_units": 240, "scale_floor": .1,
    "initial_followup_fraction": [.45, .85],
    "policies": ["rank_cost", "random"],
    "conditions": {
        "matched_id": ["id", "id"],
        "matched_future_load_shift": ["future_load_shift", "future_load_shift"],
        "mismatched_future_load_shift": ["id", "future_load_shift"],
    },
    "families": ["neural_single", "duplicate_neural", "dev_selected_single",
                 "max_family3", "bonferroni3", "max_family4_with_weak"],
    "score": "signed (prediction-lifetime)/positive_scale; maximum over fixed family",
    "budget_unit": "sum of additional passive individual follow-up durations plus setup, in fixed RUL units",
    "initial_followup_cost": "initial supplied observations excluded; incremental budget is common and absolute",
    "scope": "synthetic PHT proxy, frozen v2 NN checkpoints, fresh independent UQ cohorts",
}


@dataclass(frozen=True)
class FrozenFamily:
    prediction: np.ndarray
    scale: np.ndarray
    names: tuple[str, ...]
    plan_id: str
    version: str = "v3-signed-family"
    origin: float = 0.

    def __post_init__(self):
        f = np.array(self.prediction, float, copy=True)
        s = np.array(self.scale, float, copy=True)
        if f.ndim != 2 or f.shape != s.shape or f.shape[1] != len(self.names) or not f.shape[1]:
            raise ValueError("Require n by M prediction and scale arrays and M names")
        if not np.all(np.isfinite(f)) or not np.all(np.isfinite(s)) or np.any(s <= 0):
            raise ValueError("Finite predictions and positive finite scales required")
        if not self.plan_id or not math.isfinite(self.origin):
            raise ValueError("A frozen plan and finite common origin are required")
        f.flags.writeable = False; s.flags.writeable = False
        object.__setattr__(self, "prediction", f); object.__setattr__(self, "scale", s)

    @property
    def token(self):
        meta = json.dumps([self.names, self.plan_id, self.version, self.origin]).encode()
        return hashlib.sha256(meta + self.prediction.tobytes() + self.scale.tobytes()).hexdigest()

    def scores(self, lower):
        lower = np.asarray(lower, float)
        if lower.shape != (len(self.prediction),) or not np.all(np.isfinite(lower)) or np.any(lower < 0):
            raise ValueError("One nonnegative finite lifetime lower bound per calibration unit required")
        return (self.prediction - lower[:, None]) / self.scale

    def assert_compatible(self, *, plan_id, version, origin):
        if (plan_id, version, origin) != (self.plan_id, self.version, self.origin):
            raise ValueError("Model family, time origin and future plan must remain frozen")


@dataclass
class FamilyState:
    family: FrozenFamily
    lower: np.ndarray
    failed: np.ndarray
    cost: float = 0.
    queries: int = 0

    def apply_interval_report(self, index, left, right, *, measured_at, arrived_at):
        """An interval-censored R in (left,right] supplies lower=left, not right.

        Timestamps are provenance only. Arrival time is never substituted for
        a lifetime lower bound. For delayed messages, already stronger evidence
        is retained. The caller is responsible for truthful measurement reports.
        """
        if not all(math.isfinite(x) for x in (left, right, measured_at, arrived_at)):
            raise ValueError("Finite report required")
        if not 0 <= left <= right or measured_at > arrived_at:
            raise ValueError("Invalid interval or report chronology")
        updated = max(float(self.lower[index]), float(left))
        if updated > right:
            raise ValueError("Contradictory observation interval")
        self.lower[index] = updated
        self.failed[index] = True


class PassiveFamilyOracle:
    def __init__(self, family, lifetimes, requested_followup, setup=.02):
        lives = np.asarray(lifetimes, float)
        follow = np.asarray(requested_followup, float)
        if lives.shape != (len(family.prediction),) or follow.shape != lives.shape:
            raise ValueError("Mismatched observation shapes")
        if not np.all(np.isfinite(lives)) or not np.all(np.isfinite(follow)) or np.any(lives < 0) or np.any(follow < 0):
            raise ValueError("Nonnegative finite observation times required")
        if not math.isfinite(setup) or setup < 0:
            raise ValueError("Nonnegative finite setup required")
        self._lifetimes = lives.copy()
        self.state = FamilyState(family, np.minimum(lives, follow).copy(), (lives <= follow).copy())
        self.setup = float(setup); self._token = family.token

    def observe(self, index, duration, budget, *, plan_id=None):
        s = self.state
        if s.family.token != self._token or (plan_id is not None and plan_id != s.family.plan_id):
            raise ValueError("Frozen scoring contract changed")
        if not 0 <= index < len(s.lower) or s.failed[index] or not math.isfinite(duration) or duration <= 0:
            raise ValueError("Invalid passive observation")
        if not math.isfinite(budget) or duration + self.setup > budget - s.cost + 1e-11:
            raise ValueError("Worst-case action exceeds remaining absolute budget")
        old = s.lower[index]
        new = min(old + duration, self._lifetimes[index])
        s.lower[index] = new; s.failed[index] = self._lifetimes[index] <= old + duration
        spent = max(0., new - old) + self.setup
        s.cost += spent; s.queries += 1
        return spent


def family_quantiles(family, lower, alpha=.1, mode="max"):
    scores = family.scores(lower)
    if mode == "max":
        return np.full(scores.shape[1], upper_quantile(scores.max(axis=1), alpha))
    if mode == "bonferroni":
        return np.array([upper_quantile(scores[:, j], alpha / scores.shape[1]) for j in range(scores.shape[1])])
    raise ValueError("Unknown family calibration mode")


def lower_bounds(test_prediction, test_scale, quantiles):
    f, s, q = np.asarray(test_prediction, float), np.asarray(test_scale, float), np.asarray(quantiles, float)
    if f.shape != s.shape or q.shape != f.shape or not np.all(np.isfinite(f)) or np.any(s <= 0) or not np.all(np.isfinite(s)) or np.any(np.isnan(q)):
        raise ValueError("Invalid test prediction, scale or quantiles")
    return np.maximum(0., f - s * q)


def threshold_tasks(family, test_prediction, test_scale, horizon, alpha=.1, mode="max"):
    if not math.isfinite(horizon) or horizon <= 0:
        raise ValueError("The fixed physical horizon must be strictly positive")
    f, s = np.asarray(test_prediction, float), np.asarray(test_scale, float)
    if f.shape != (len(family.names),) or s.shape != f.shape or np.any(s <= 0) or not np.all(np.isfinite(f)) or not np.all(np.isfinite(s)):
        raise ValueError("Test model order and scales must match family")
    r = (f - horizon) / s
    if mode == "max":
        target = float(r.max())
        required = np.max(family.prediction - family.scale * target, axis=1)
        return [(required, conformal_rank(len(required), alpha), "common_max", target)]
    if mode == "bonferroni":
        return [(family.prediction[:, j] - family.scale[:, j] * r[j],
                 conformal_rank(len(family.prediction), alpha / len(family.names)), str(j), float(r[j]))
                for j in range(len(family.names))]
    raise ValueError("Unknown calibration mode")


def feasibility_tasks(state, tasks, remaining, setup=.02, max_queries=128):
    candidates = []; reasons = []
    for required, k, key, target in tasks:
        if k > len(state.lower):
            reasons.append("rank_exceeds_n"); continue
        passed = state.lower >= required - 1e-12
        need = max(0, k - int(passed.sum()))
        if not need:
            return {"reason": "target_reached", "lower_cost": 0., "tasks": []}
        eligible = np.flatnonzero((~passed) & (~state.failed))
        if len(eligible) < need:
            reasons.append("irreversible_failures"); continue
        if max_queries - state.queries < need:
            reasons.append("query_cap_lower_bound"); continue
        durations = np.maximum(0., required[eligible] - state.lower[eligible])
        order = np.argsort(durations, kind="stable")
        lower = float((durations[order[:need]] + setup).sum())
        if lower > remaining + 1e-11:
            reasons.append("cost_lower_bound"); continue
        candidates.append({"key": key, "target": target, "needed": need, "lower_cost": lower,
                           "indices": eligible[order], "durations": durations[order]})
    if candidates:
        return {"reason": "potentially_feasible", "lower_cost": min(c["lower_cost"] for c in candidates), "tasks": candidates}
    reason = reasons[0] if reasons and len(set(reasons)) == 1 else "all_target_paths_infeasible"
    return {"reason": reason, "lower_cost": None, "tasks": []}


def run_acquisition(oracle, test_prediction, test_scale, budget, horizon, *, mode="max", policy="rank_cost", seed=0, alpha=.1):
    if policy not in {"rank_cost", "random"} or not math.isfinite(budget) or budget < 0:
        raise ValueError("Invalid policy or absolute budget")
    s = oracle.state; rng = np.random.default_rng(seed)
    tasks = threshold_tasks(s.family, test_prediction, test_scale, horizon, alpha, mode)
    initial = s.lower.copy(); trace = []; selector_seconds = 0.; started = perf_counter()
    while True:
        choose_start = perf_counter()
        gate = feasibility_tasks(s, tasks, budget - s.cost, oracle.setup, CONFIG["max_queries"])
        if gate["reason"] != "potentially_feasible":
            selector_seconds += perf_counter() - choose_start; break
        options = gate["tasks"]
        task = min(options, key=lambda c: (c["lower_cost"], c["key"]))
        affordable = np.flatnonzero(task["durations"] + oracle.setup <= budget - s.cost + 1e-11)
        if not len(affordable):
            raise AssertionError("Necessary cost bound admitted no affordable action")
        pick = int(affordable[0] if policy == "rank_cost" else rng.choice(affordable))
        index = int(task["indices"][pick]); duration = float(task["durations"][pick])
        selection_time = perf_counter() - choose_start; selector_seconds += selection_time
        spent = oracle.observe(index, duration, budget)
        q = family_quantiles(s.family, s.lower, alpha, mode)
        bounds = lower_bounds(test_prediction, test_scale, q)
        trace.append({"query": s.queries, "index": index, "planned_duration": duration,
                      "actual_cost": spent, "cumulative_cost": s.cost,
                      "selected_target_model": task["key"], "selector_seconds": selection_time,
                      "quantiles": q.tolist(), "best_lower": float(bounds.max())})
    q = family_quantiles(s.family, s.lower, alpha, mode)
    bounds = lower_bounds(test_prediction, test_scale, q)
    attained = bool(bounds.max() >= horizon - 1e-10)
    if attained != (gate["reason"] == "target_reached"):
        raise AssertionError("Physical horizon and rank target disagree")
    return {"cost": s.cost, "queries": s.queries, "success": int(attained),
            "stop_reason": gate["reason"], "first_hit_cost": s.cost if attained else None,
            "restricted_cost": s.cost if attained else budget,
            "lower_bounds": bounds.tolist(), "best_lower": float(bounds.max()),
            "selected_model": int(np.argmax(bounds)), "quantiles": q.tolist(),
            "selector_seconds": selector_seconds, "policy_seconds": perf_counter() - started,
            "initial_lower": initial}, trace


def audit_path(family, lives, test_life, initial_lower, trace, final_state, test_prediction, test_scale, budget, horizon, mode, alpha=.1, setup=.02):
    full_scores = family.scores(lives)
    qfull = family_quantiles(family, lives, alpha, mode)
    full_bounds = lower_bounds(test_prediction, test_scale, qfull)
    lower = initial_lower.copy(); cost = 0.
    checks = {"states_checked": 0, "score_dominance": 0, "quantile_dominance": 0,
              "budget": 0, "first_hit": 0, "replay": 0, "coverage_inclusion": 0,
              "monotone_bounds": 0, "horizon_equivalence": 0}
    previous = np.zeros(len(family.names))
    def check(is_terminal):
        nonlocal previous
        scores = family.scores(lower); q = family_quantiles(family, lower, alpha, mode)
        bounds = lower_bounds(test_prediction, test_scale, q)
        checks["states_checked"] += 1
        checks["score_dominance"] += int(np.any(scores < full_scores - 1e-10))
        checks["quantile_dominance"] += int(np.any(q < qfull - 1e-10))
        checks["budget"] += int(cost > budget + 1e-9)
        checks["monotone_bounds"] += int(np.any(bounds < previous - 1e-9))
        checks["coverage_inclusion"] += int(full_bounds.max() <= test_life + 1e-9 and bounds.max() > test_life + 1e-9)
        checks["first_hit"] += int(bounds.max() >= horizon - 1e-10 and not is_terminal)
        tasks = threshold_tasks(family, test_prediction, test_scale, horizon, alpha, mode)
        attained_rank = any(k <= len(lower) and int(np.sum(lower >= req-1e-12)) >= k for req,k,_,_ in tasks)
        checks["horizon_equivalence"] += int(attained_rank != bool(bounds.max() >= horizon-1e-10))
        previous = bounds
        return q, bounds
    check(not trace)
    for i, step in enumerate(trace):
        index = step["index"]; duration = step["planned_duration"]
        checks["budget"] += int(duration + setup > budget - cost + 1e-9)
        old = lower[index]; lower[index] = min(old + duration, lives[index])
        cost += max(0., lower[index] - old) + setup
        q, bounds = check(i == len(trace) - 1)
        checks["replay"] += int(not np.allclose(q, step["quantiles"], atol=1e-10, rtol=0))
        checks["replay"] += int(abs(float(bounds.max()) - step["best_lower"]) > 1e-9)
    checks["replay"] += int(not np.allclose(lower, final_state.lower, atol=1e-10, rtol=0) or abs(cost-final_state.cost) > 1e-9)
    return checks, qfull, full_bounds


def _csv(path, rows):
    if not rows: return
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def _predict_all(obs, clocks):
    values = []; times = []
    for clock in clocks:
        t = perf_counter(); values.append(physical_predict(obs, clock)["rul"]); times.append(perf_counter()-t)
    f = np.column_stack(values)
    t = perf_counter()
    weak = np.maximum(0., f[:, 2] + 6. + 8. * np.sin(47. * obs.sensor[:, -1]))
    times.append(perf_counter()-t)
    return np.column_stack((f, weak)), times


def _family_definitions(selected):
    return {
        "neural_single": ([2], "max"), "duplicate_neural": ([2, 2, 2], "max"),
        "dev_selected_single": ([selected], "max"), "max_family3": ([0, 1, 2], "max"),
        "bonferroni3": ([0, 1, 2], "bonferroni"), "max_family4_with_weak": ([0, 1, 2, 3], "max"),
    }


def summarize(rows, seeds):
    summary = []
    for condition in CONFIG["conditions"]:
        for family in CONFIG["families"]:
            for budget in CONFIG["absolute_budgets"]:
                for policy in CONFIG["policies"]:
                    rr = [r for r in rows if (r["condition"],r["family"],r["budget"],r["policy"]) == (condition,family,budget,policy)]
                    n=len(rr); covered=sum(r["covered_all_models"] for r in rr); success=sum(r["success"] for r in rr)
                    summary.append({"condition": condition, "family": family, "budget": budget, "policy": policy,
                        "cohorts": n, "coverage_count": covered, "coverage": covered/n,
                        "coverage_wilson_95_descriptive": wilson_interval(covered,n),
                        "success_count": success, "success_rate": success/n,
                        "mean_best_lower": float(np.mean([r["best_lower"] for r in rr])),
                        "mean_cost": float(np.mean([r["cost"] for r in rr])),
                        "mean_restricted_cost": float(np.mean([r["restricted_cost"] for r in rr])),
                        "mean_queries": float(np.mean([r["queries"] for r in rr])),
                        "mean_selector_seconds": float(np.mean([r["selector_seconds"] for r in rr])),
                        "mean_required_model_inference_seconds": float(np.mean([r["required_model_inference_seconds"] for r in rr])),
                        "full_information_coverage": float(np.mean([r["full_covered_all_models"] for r in rr])),
                        "full_information_target_rate": float(np.mean([r["full_target_attainable"] for r in rr])),
                        "exchangeable": condition != "mismatched_future_load_shift",
                        "by_seed": [{"seed": seed,
                            "success": float(np.mean([r["success"] for r in rr if r["data_seed"]==seed])),
                            "coverage": float(np.mean([r["covered_all_models"] for r in rr if r["data_seed"]==seed]))} for seed in seeds]})
    return summary


def run_experiment(output_dir, seeds):
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]; started = perf_counter()
    rows = []; query_rows = []; model_rows = []; paired = []; raw_by_seed = {}
    checks = {key:0 for key in ["states_checked","score_dominance","quantile_dominance","budget","first_hit","replay","coverage_inclusion","monotone_bounds","horizon_equivalence","duplicate_disagreements","family_expansion_quantile_violations"]}
    for seed in seeds:
        checkpoint = root / "results/v2/pht/models" / f"clock_{seed}_nonlinear_clock_11.npz"
        neural = NeuralClock(11); neural.net = MLP.load(checkpoint)
        train, _ = generate_data(320, int(seed)*1000+101, "nonlinear_clock", "id")
        parametric, param_info = fit_parametric_clock(train)
        clocks = [nominal_clock, parametric, neural]
        scale_seed=81_000_000+int(seed)*10_000
        scale_obs, scale_truth = generate_data(CONFIG["scale_fit_units"], scale_seed, "nonlinear_clock", "id")
        fit_prediction, fit_times = _predict_all(scale_obs, clocks)
        scales = np.maximum(CONFIG["scale_floor"], np.sqrt(np.mean((fit_prediction-scale_truth.rul[:,None])**2,axis=0)))
        dev_obs, dev_truth = generate_data(CONFIG["development_selection_units"], scale_seed+1, "nonlinear_clock", "id")
        dev_prediction, dev_times = _predict_all(dev_obs, clocks)
        dev_rmse = np.sqrt(np.mean((dev_prediction-dev_truth.rul[:,None])**2,axis=0))
        selected = int(np.argmin(dev_rmse[:3])); families=_family_definitions(selected)
        np.savez_compressed(out/f"independent_fit_seed{seed}.npz", scale_prediction=fit_prediction,
                            evaluation_scale_rul=scale_truth.rul, scales=scales,
                            development_prediction=dev_prediction,evaluation_development_rul=dev_truth.rul)
        model_rows.append({"data_seed":int(seed),"checkpoint":str(checkpoint.relative_to(root)),
            "checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "checkpoint_initialization_seed":11,"neural_refit":False,"parametric_fit":param_info,
            "scale_fit_seed":scale_seed,"development_seed":scale_seed+1,"scales":scales.tolist(),
            "development_rmse":dev_rmse.tolist(),"development_selected_index":selected,
            "fit_prediction_seconds":sum(fit_times)+sum(dev_times)})
        raw = []
        for ci,(condition,(cal_condition,test_condition)) in enumerate(CONFIG["conditions"].items()):
            for cohort in range(CONFIG["cohorts_per_seed_and_condition"]):
                data=scale_seed+100+ci*1000+2*cohort
                cal_obs,cal_truth=generate_data(CONFIG["n_calibration"],data,"nonlinear_clock",cal_condition)
                test_obs,test_truth=generate_data(1,data+1,"nonlinear_clock",test_condition)
                cf,ctime=_predict_all(cal_obs,clocks);tf,ttime=_predict_all(test_obs,clocks);tf=tf[0]
                # Common supplied observation process across every family.
                fraction=np.random.default_rng(data+5000).uniform(*CONFIG["initial_followup_fraction"],len(cf))
                follow=np.maximum(0.,cf[:,2]*fraction)
                plan="frozen-plan:"+hashlib.sha256(cal_obs.future_load.tobytes()+test_obs.future_load.tobytes()).hexdigest()
                common={"data_seed":int(seed),"condition":condition,"cohort":cohort,"required_horizon":CONFIG["required_horizon"]}
                raw.append({"condition":condition,"cohort":cohort,"cal_prediction":cf,"test_prediction":tf,
                    "evaluation_cal_rul":cal_truth.rul,"evaluation_test_rul":float(test_truth.rul[0]),
                    "requested_followup":follow,"future_plan_id":plan})
                fullq3=upper_quantile(np.max((cf[:,:3]-cal_truth.rul[:,None])/scales[None,:3],axis=1),CONFIG["alpha"])
                fullq4=upper_quantile(np.max((cf-cal_truth.rul[:,None])/scales[None,:],axis=1),CONFIG["alpha"])
                checks["family_expansion_quantile_violations"]+=int(fullq4<fullq3-1e-12)
                for budget in CONFIG["absolute_budgets"]:
                    for policy in CONFIG["policies"]:
                        duplicate_reference=None
                        for name,(ids,mode) in families.items():
                            family=FrozenFamily(cf[:,ids],np.tile(scales[ids],(len(cf),1)),tuple(str(i) for i in ids),plan)
                            oracle=PassiveFamilyOracle(family,cal_truth.rul,follow,CONFIG["setup_cost"])
                            result,trace=run_acquisition(oracle,tf[ids],scales[ids],budget,CONFIG["required_horizon"],
                                mode=mode,policy=policy,seed=data+9000,alpha=CONFIG["alpha"])
                            initial=result.pop("initial_lower")
                            audit,qfull,fullbounds=audit_path(family,cal_truth.rul,float(test_truth.rul[0]),initial,trace,oracle.state,
                                tf[ids],scales[ids],budget,CONFIG["required_horizon"],mode,CONFIG["alpha"],CONFIG["setup_cost"])
                            for k,v in audit.items(): checks[k]+=v
                            unique=set(ids); inference_ids=unique|({2} if 3 in unique else set())
                            inference=sum(ctime[j]+ttime[j] for j in inference_ids)
                            bounds=result.pop("lower_bounds");quantiles=result.pop("quantiles")
                            row={**common,"family":name,"mode":mode,"budget":budget,"policy":policy,
                                "family_size":len(ids),"unique_base_inferences":len(inference_ids),
                                "required_model_inference_seconds":inference,
                                "covered_all_models":int(max(bounds)<=test_truth.rul[0]+1e-9),
                                "full_covered_all_models":int(fullbounds.max()<=test_truth.rul[0]+1e-9),
                                "full_target_attainable":int(fullbounds.max()>=CONFIG["required_horizon"]-1e-9),
                                "full_best_lower":float(fullbounds.max()),"evaluation_only_test_rul":float(test_truth.rul[0]),
                                **result,"lower_bounds_json":json.dumps(bounds),"quantiles_json":json.dumps(quantiles)}
                            rows.append(row)
                            for step in trace:
                                query_rows.append({**common,"family":name,"budget":budget,"policy":policy,
                                    **{k:v for k,v in step.items() if k!="quantiles"},"quantiles_json":json.dumps(step["quantiles"])})
                            identity=(row["success"],row["cost"],row["best_lower"],row["queries"])
                            if name=="neural_single":duplicate_reference=identity
                            if name=="duplicate_neural":checks["duplicate_disagreements"]+=int(identity!=duplicate_reference)
        raw_by_seed[seed]=raw
        np.savez_compressed(out/f"evaluation_only_replay_seed{seed}.npz",**{k:np.asarray([r[k] for r in raw]) for k in raw[0]})
    for condition in CONFIG["conditions"]:
        for family in CONFIG["families"]:
            for budget in CONFIG["absolute_budgets"]:
                rr=[r for r in rows if (r["condition"],r["family"],r["budget"])==(condition,family,budget)]
                a={(r["data_seed"],r["cohort"]):r for r in rr if r["policy"]=="random"}
                b={(r["data_seed"],r["cohort"]):r for r in rr if r["policy"]=="rank_cost"}
                delta=np.array([b[k]["success"]-a[k]["success"] for k in a]); cost=np.array([b[k]["restricted_cost"]-a[k]["restricted_cost"] for k in a])
                rng=np.random.default_rng(9621); boot=rng.integers(len(a),size=(1500,len(a)))
                paired.append({"condition":condition,"family":family,"budget":budget,"paired_cohorts":len(a),
                    "rank_minus_random_success":float(delta.mean()),"success_ci95_descriptive":np.quantile(delta[boot].mean(1),[.025,.975]).tolist(),
                    "rank_minus_random_restricted_cost":float(cost.mean()),"restricted_cost_ci95_descriptive":np.quantile(cost[boot].mean(1),[.025,.975]).tolist()})
    result={"module":"finite_family_passive_uq","config":CONFIG,"data_seeds":list(seeds),"models":model_rows,
        "counts":{"independent_cohorts":sum(len(r) for r in raw_by_seed.values()),"paired_method_budget_policy_rows":len(rows),"actual_queries":len(query_rows)},
        "checks":checks,"summary":summarize(rows,seeds),"paired_policy_comparisons":paired,
        "scope":[
            "The finite model family, scales, origin and plans are fixed before calibration. Signed max-score exchangeability yields simultaneous marginal coverage across all fixed models and all passive stopping times.",
            "This is not model-conditional, survival-conditional or shifted-calibration coverage. Mismatched-future results are descriptive only.",
            "H=10 and budgets 0,10,40 are identical positive physical tasks for every family. No budget or horizon depends on residual scale.",
            "Scales and development single-model selection use separate independent samples. Test lifetimes are evaluator-only.",
            "The weak predictor is a fixed observable perturbation of the frozen neural prediction; expanding a family cannot lower its max-score quantile, but may change the best lower bound.",
            "Inference times are measured per unique base model on each shared cohort; families reuse these measured calls. Selector cost includes terminal no-op decisions. No duplicate neural call is charged when cached predictions suffice.",
            "The same independent cohort is reused across families, policies and budgets. Pooled intervals are descriptive conditional on three saved model groups.",
            "Irreversible failure feasibility is relative to the implemented action library, which offers additional passive follow-up but no refinement of an already reported failure interval.",
            "The original sensor-to-PHT LSTM is not reproduced; this consumes saved synthetic clock models.",
        ],"elapsed_seconds":perf_counter()-started,
        "references":["https://arxiv.org/abs/2103.09763","https://arxiv.org/abs/2408.07066"]}
    if any(v for k,v in checks.items() if k!="states_checked"):
        raise AssertionError(f"Passive family contract violations: {checks}")
    _csv(out/"cohort_trials.csv",rows);_csv(out/"query_traces.csv",query_rows)
    (out/"summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    return result
