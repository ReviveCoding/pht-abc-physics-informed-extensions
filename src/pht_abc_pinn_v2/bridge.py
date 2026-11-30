"""Consume a saved PHT predictor in passive censored-score UQ.

No beta planning model is imposed on the learned predictor's RUL errors.
Policies see only the frozen prediction/scale, observed follow-up and event
indicators. Lifetimes and complete scores are evaluator/oracle inputs only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from pht_abc_pinn.nn import MLP
from pht_abc_pinn.uq import FrozenScore, upper_quantile, wilson_interval
from pht_abc_pinn_v2.pht import NeuralClock, generate_data, physical_predict
from pht_abc_pinn_v2.uq import PassiveTaskOracle, run_acquisition, rul_horizon_quantile_target


CONFIG = {
    "cohorts_per_seed_and_condition": 50,
    "n_calibration": 39,
    "alpha": .1,
    "scale_fit_objects": 120,
    "scale_floor": .1,
    "scale_fit_condition": "id",
    "generating_law": "nonlinear_clock",
    "checkpoint_initialization_seed": 11,
    "reference_target_quantile": .8,
    "budget_scale_multipliers": [0., 3., 9.],
    "setup_scale_multiplier": .02,
    "initial_followup_score_offsets": [.6, 1.2],
    "policies": ["random", "rank_cost"],
    "conditions": {
        "matched_id": ["id", "id"],
        "matched_future_load_shift": ["future_load_shift", "future_load_shift"],
        "mismatched_future_load_shift": ["id", "future_load_shift"],
    },
    "stop_rule": "first quantile-target hit, with zero required horizon handled without acquisition",
    "budget_unit": "sum of additional individual follow-up duration and setup cost; both in RUL time units",
    "initial_followup_cost": "initial observations are supplied; incremental acquisition alone is charged",
    "planner": "not_used_for_random_or_rank_cost",
}


def _seed_base(data_seed):
    return 7_000_000 + int(data_seed) * 10_000


def load_frozen_predictor(output_dir, data_seed):
    path = Path(output_dir).parent / "pht" / "models" / f"clock_{data_seed}_nonlinear_clock_11.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Run PHT v2 first; required trained checkpoint is missing: {path}")
    model = NeuralClock(CONFIG["checkpoint_initialization_seed"])
    model.net = MLP.load(path)
    if model.net.dims != [1, 8, 1]:
        raise ValueError("Unexpected saved PHT clock architecture.")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return model, {"checkpoint_path": str(path.resolve()), "checkpoint_sha256": digest,
                   "data_seed": int(data_seed), "initialization_seed": 11,
                   "architecture": model.net.dims, "trained_law": CONFIG["generating_law"],
                   "model_refit_in_bridge": False}


def estimate_frozen_scale(clock, data_seed):
    seed = _seed_base(data_seed) + 1
    observed, truth = generate_data(CONFIG["scale_fit_objects"], seed,
                                    CONFIG["generating_law"], "id")
    predicted = physical_predict(observed, clock)["rul"]
    rmse = float(np.sqrt(np.mean((predicted - truth.rul) ** 2)))
    scale = max(CONFIG["scale_floor"], rmse)
    return scale, {"scale_fit_seed": seed, "scale_fit_objects": len(observed),
                   "scale_fit_rul_rmse": rmse, "frozen_scale": scale,
                   "scale_labels": "independent ID fit only; no calibration/test labels used"}, \
        {"times": observed.times, "loads": observed.loads, "sensor": observed.sensor,
         "future_load": observed.future_load, "prediction": predicted,
         "evaluation_rul": truth.rul}


def initial_followup(prediction, scale, rng):
    """Requested follow-up depends only on predictions and an external draw."""
    if scale <= 0 or not np.isfinite(scale):
        raise ValueError("Scale must be frozen, finite and positive.")
    offset = rng.uniform(*CONFIG["initial_followup_score_offsets"], len(prediction))
    return np.maximum(0., np.asarray(prediction) - scale * offset)


def horizon_requirement(prediction, scale):
    """Fix the task before any test outcome is revealed."""
    required = max(0., float(prediction) - CONFIG["reference_target_quantile"] * scale)
    target = rul_horizon_quantile_target(prediction, scale, required)
    return required, target


def replay_pathwise_checks(score, calibration_lifetimes, requested_followup, traces,
                          final_state, full_quantile, budget, setup, target,
                          initial_quantile, scale):
    """Evaluator-only replay, never consulted by either acquisition policy."""
    lives = np.asarray(calibration_lifetimes)
    observed = np.minimum(requested_followup, lives).copy()
    complete = score.evaluate(lives)
    spent, checked_states = 0., 0
    violations = {"score_dominance": 0, "quantile_dominance": 0, "actual_budget": 0,
                  "planned_budget": 0, "first_hit_stop": 0, "replay_consistency": 0}
    if initial_quantile <= target + 1e-12 and traces:
        violations["first_hit_stop"] += 1
    def check():
        nonlocal checked_states
        checked_states += 1
        upper = score.evaluate(observed)
        violations["score_dominance"] += int(np.any(upper < complete - 1e-12))
        violations["quantile_dominance"] += int(upper_quantile(upper, CONFIG["alpha"]) < full_quantile - 1e-12)
        violations["actual_budget"] += int(spent > budget + 1e-10 * max(1., scale))
    check()
    for qi, row in enumerate(traces):
        index, duration = int(row["index"]), float(row["planned_duration"])
        violations["planned_budget"] += int(duration + setup > budget - spent + 1e-10 * max(1., scale))
        old = observed[index]
        observed[index] = min(old + duration, lives[index])
        spent += max(0., observed[index] - old) + setup
        check()
        q = upper_quantile(score.evaluate(observed), CONFIG["alpha"])
        violations["replay_consistency"] += int(abs(q - row["quantile"]) > 1e-11)
        violations["replay_consistency"] += int(abs(spent - row["cumulative_cost"]) > 1e-10 * max(1., scale))
        if q <= target + 1e-12 and qi < len(traces) - 1:
            violations["first_hit_stop"] += 1
    violations["replay_consistency"] += int(not np.allclose(observed, final_state.censor_or_event, atol=1e-11, rtol=0))
    violations["replay_consistency"] += int(abs(spent - final_state.cost) > 1e-10 * max(1., scale))
    return {"checked_states": checked_states, **violations}


def run_one_policy(calibration_prediction, calibration_lifetimes, requested_followup,
                   observable_features, scale, predictor_hash, cohort_id, plan_id,
                   test_prediction, test_lifetime, budget_multiplier, policy, random_seed):
    if policy not in CONFIG["policies"]:
        raise ValueError("The PHT bridge permits only random and rank_cost; no surrogate planner is assumed.")
    required_horizon, target = horizon_requirement(test_prediction, scale)
    budget = float(budget_multiplier) * scale
    score = FrozenScore(np.asarray(calibration_prediction), np.full(len(calibration_prediction), scale),
                        predictor_version="pht-checkpoint-sha256:" + predictor_hash,
                        score_version="positive-part-frozen-pht-rul-v1", origin=0., cohort_id=cohort_id)
    setup = CONFIG["setup_scale_multiplier"] * scale
    oracle = PassiveTaskOracle(calibration_lifetimes, requested_followup, observable_features,
                               score, setup=setup, plan_id=plan_id)
    full_scores = score.evaluate(calibration_lifetimes)
    q_full = upper_quantile(full_scores, CONFIG["alpha"])
    # L=max(0,pred-s*q) already satisfies a zero required horizon. No costly
    # query is justified for that vacuous task, even if q itself exceeds target.
    active_budget = budget if required_horizon > 0 else 0.
    result, traces = run_acquisition(oracle, active_budget, policy, CONFIG["planner"], random_seed,
                                     target=target, alpha=CONFIG["alpha"])
    checks = replay_pathwise_checks(score, calibration_lifetimes, requested_followup, traces,
                                    oracle.state, q_full, budget, setup, target, result["initial_q"], scale)
    lower = max(0., float(test_prediction) - scale * result["final_q"])
    full_lower = max(0., float(test_prediction) - scale * q_full)
    tolerance = 1e-10 * max(1., scale)
    covered = bool(lower <= test_lifetime + tolerance)
    full_covered = bool(full_lower <= test_lifetime + tolerance)
    attained = bool(lower >= required_horizon - tolerance)
    checks["pathwise_coverage_inclusion"] = int(full_covered and not covered)
    checks["horizon_quantile_equivalence"] = int(required_horizon > 0 and attained != bool(result["target_success"]))
    if required_horizon <= 0:
        result["stop_reason"] = "zero_required_horizon_no_acquisition"
    row = {
        "budget_multiplier": float(budget_multiplier), "policy": policy,
        "frozen_scale": scale, "budget": budget, "setup_cost": setup,
        "test_prediction": float(test_prediction), "required_horizon": required_horizon,
        "target_quantile": target, "zero_required_horizon": required_horizon == 0,
        "q_full": q_full, "lower_rul": lower, "full_information_lower_rul": full_lower,
        "covered": int(covered), "full_information_covered": int(full_covered),
        "horizon_attained": int(attained),
        "full_information_horizon_attainable": int(full_lower >= required_horizon - tolerance),
        "evaluation_only_test_rul": float(test_lifetime),
        "cost_in_scale_units": result["cost"] / scale,
        "score_token": score.token, "future_plan_id": plan_id,
        **result,
        "pathwise_checked_states": checks["checked_states"],
        "pathwise_violation_count": sum(v for k, v in checks.items() if k != "checked_states"),
    }
    return row, traces, checks


def _write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _summaries(rows, data_seeds):
    summaries = []
    for condition in CONFIG["conditions"]:
        for multiplier in CONFIG["budget_scale_multipliers"]:
            for policy in CONFIG["policies"]:
                selected = [r for r in rows if r["condition"] == condition and r["budget_multiplier"] == multiplier and r["policy"] == policy]
                n = len(selected)
                coverage = sum(r["covered"] for r in selected)
                attained = sum(r["horizon_attained"] for r in selected)
                success = sum(r["target_success"] for r in selected)
                hit = [r["first_hit_cost"] / r["frozen_scale"] for r in selected if r["first_hit_cost"] is not None]
                by_seed = []
                for seed in data_seeds:
                    rr = [r for r in selected if r["data_seed"] == seed]
                    by_seed.append({"data_seed": int(seed), "cohorts": len(rr),
                                    "coverage": float(np.mean([r["covered"] for r in rr])),
                                    "horizon_attainment": float(np.mean([r["horizon_attained"] for r in rr])),
                                    "mean_cost_in_scale_units": float(np.mean([r["cost_in_scale_units"] for r in rr]))})
                summaries.append({"condition": condition, "budget_multiplier": multiplier, "policy": policy,
                                  "cohorts": n, "n_model_data_seeds": len(data_seeds),
                                  "coverage_count": coverage, "coverage": coverage / n,
                                  "coverage_wilson_95_descriptive": wilson_interval(coverage, n),
                                  "horizon_attainment_count": attained, "horizon_attainment": attained / n,
                                  "quantile_target_success_count": success, "quantile_target_success": success / n,
                                  "mean_actual_cost_in_scale_units": float(np.mean([r["cost_in_scale_units"] for r in selected])),
                                  "mean_actual_cost_rul_units": float(np.mean([r["cost"] for r in selected])),
                                  "mean_queries": float(np.mean([r["queries"] for r in selected])),
                                  "mean_final_quantile": float(np.mean([r["final_q"] for r in selected])),
                                  "mean_lower_rul": float(np.mean([r["lower_rul"] for r in selected])),
                                  "mean_first_hit_cost_in_scale_units_among_successes": float(np.mean(hit)) if hit else None,
                                  "mean_restricted_cost_to_target_in_scale_units": float(np.mean([r["restricted_cost_to_target"] / r["frozen_scale"] for r in selected])),
                                  "stop_reasons": {reason: sum(r["stop_reason"] == reason for r in selected) for reason in sorted({r["stop_reason"] for r in selected})},
                                  "by_data_seed": by_seed,
                                  "exchangeability_condition_satisfied": condition != "mismatched_future_load_shift"})
    return summaries


def _paired(rows, seeds):
    output = []
    for condition in CONFIG["conditions"]:
        for multiplier in CONFIG["budget_scale_multipliers"]:
            differences = []
            for seed in seeds:
                r = {x["cohort_index"]: x for x in rows if x["data_seed"] == seed and x["condition"] == condition and x["budget_multiplier"] == multiplier and x["policy"] == "random"}
                c = {x["cohort_index"]: x for x in rows if x["data_seed"] == seed and x["condition"] == condition and x["budget_multiplier"] == multiplier and x["policy"] == "rank_cost"}
                differences.append({"data_seed": int(seed), "paired_cohorts": len(r),
                                    "horizon_attainment_difference": float(np.mean([c[i]["horizon_attained"] - r[i]["horizon_attained"] for i in r])),
                                    "coverage_difference": float(np.mean([c[i]["covered"] - r[i]["covered"] for i in r])),
                                    "actual_cost_difference_in_scale_units": float(np.mean([c[i]["cost_in_scale_units"] - r[i]["cost_in_scale_units"] for i in r])),
                                    "restricted_cost_difference_in_scale_units": float(np.mean([(c[i]["restricted_cost_to_target"] - r[i]["restricted_cost_to_target"]) / c[i]["frozen_scale"] for i in r]))})
            output.append({"condition": condition, "budget_multiplier": multiplier, "contrast": "rank_cost_minus_random",
                           "n_independent_model_data_seeds": len(seeds), "paired_seed_differences": differences,
                           "mean_horizon_attainment_difference": float(np.mean([d["horizon_attainment_difference"] for d in differences])),
                           "mean_cost_difference_in_scale_units": float(np.mean([d["actual_cost_difference_in_scale_units"] for d in differences])),
                           "repeated_budgets_and_policies_are_not_independent_cohorts": True})
    return output


def run_experiment(out: Path, seeds: list[int]):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(seed) for seed in seeds]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Use unique data seeds.")
    started = perf_counter()
    rows, query_rows, models, full_rows, cohort_points = [], [], [], [], []
    checks = {"checked_states": 0, "score_dominance": 0, "quantile_dominance": 0,
              "actual_budget": 0, "planned_budget": 0, "first_hit_stop": 0,
              "replay_consistency": 0, "pathwise_coverage_inclusion": 0,
              "horizon_quantile_equivalence": 0}
    for data_seed in seeds:
        clock, model_info = load_frozen_predictor(out, data_seed)
        scale, scale_info, scale_points = estimate_frozen_scale(clock, data_seed)
        models.append({**model_info, **scale_info})
        np.savez_compressed(out / f"scale_fit_seed{data_seed}.npz", **scale_points)
        seed_replays = []
        for cindex, (condition, (cal_condition, test_condition)) in enumerate(CONFIG["conditions"].items()):
            for cohort in range(CONFIG["cohorts_per_seed_and_condition"]):
                source_seed = _seed_base(data_seed) + 100 + cindex * 1000 + 2 * cohort
                cal_obs, cal_truth = generate_data(CONFIG["n_calibration"], source_seed, CONFIG["generating_law"], cal_condition)
                test_obs, test_truth = generate_data(1, source_seed + 1, CONFIG["generating_law"], test_condition)
                predicted = physical_predict(cal_obs, clock)["rul"]
                test_prediction = float(physical_predict(test_obs, clock)["rul"][0])
                follow = initial_followup(predicted, scale, np.random.default_rng(source_seed + 5000))
                cohort_id = f"pht-bridge-{data_seed}-{condition}-{cohort}"
                plan_hash = hashlib.sha256(cal_obs.future_load.tobytes() + test_obs.future_load.tobytes()).hexdigest()
                plan_id = "frozen-pht-future-load:" + plan_hash
                common = {"data_seed": data_seed, "condition": condition, "cohort_index": cohort,
                          "cohort_id": cohort_id, "calibration_data_seed": source_seed, "test_data_seed": source_seed + 1}
                complete = np.maximum((predicted - cal_truth.rul) / scale, 0.)
                full_q = upper_quantile(complete, CONFIG["alpha"])
                full_lower = max(0., test_prediction - scale * full_q)
                required, target = horizon_requirement(test_prediction, scale)
                full_rows.append({**common, "frozen_scale": scale, "test_prediction": test_prediction,
                                  "required_horizon": required, "target_quantile": target,
                                  "complete_quantile": full_q, "full_lower_rul": full_lower,
                                  "evaluation_only_test_rul": float(test_truth.rul[0]),
                                  "covered": int(full_lower <= test_truth.rul[0] + 1e-10 * max(1., scale)),
                                  "horizon_attainable": int(full_lower >= required - 1e-10 * max(1., scale))})
                for multiplier in CONFIG["budget_scale_multipliers"]:
                    for pindex, policy in enumerate(CONFIG["policies"]):
                        # Common random numbers across budgets. Different
                        # affordable sets can still produce different actions.
                        result, traces, path_checks = run_one_policy(
                            predicted, cal_truth.rul, follow, cal_obs.future_load, scale,
                            model_info["checkpoint_sha256"], cohort_id, plan_id,
                            test_prediction, float(test_truth.rul[0]), multiplier, policy,
                            source_seed + 9000 + pindex)
                        rows.append({**common, **result})
                        query_rows.extend({**common, "budget_multiplier": multiplier, "policy": policy, **q} for q in traces)
                        for key, value in path_checks.items():
                            checks[key] += int(value)
                point = {"cal_times": cal_obs.times, "cal_loads": cal_obs.loads, "cal_sensor": cal_obs.sensor,
                         "cal_future_load": cal_obs.future_load, "test_times": test_obs.times[0],
                         "test_loads": test_obs.loads[0], "test_sensor": test_obs.sensor[0],
                         "test_future_load": test_obs.future_load[0], "cal_prediction": predicted,
                         "test_prediction": test_prediction, "frozen_scale": scale,
                         "requested_initial_followup": follow, "evaluation_only_cal_rul": cal_truth.rul,
                         "evaluation_only_test_rul": test_truth.rul[0], "evaluation_only_complete_scores": complete,
                         "calibration_data_seed": source_seed, "test_data_seed": source_seed + 1,
                         "condition": condition, "cohort_index": cohort, "future_plan_id": plan_id}
                seed_replays.append(point)
                cohort_points.append({**common, "model_sha256": model_info["checkpoint_sha256"],
                                      "frozen_scale": scale, "future_plan_id": plan_id})
        np.savez_compressed(out / f"cohort_points_seed{data_seed}.npz",
                            **{key: np.asarray([row[key] for row in seed_replays]) for key in seed_replays[0]})
    full_summary = []
    for condition in CONFIG["conditions"]:
        rr = [r for r in full_rows if r["condition"] == condition]
        full_summary.append({"condition": condition, "unique_cohorts": len(rr),
                             "coverage": float(np.mean([r["covered"] for r in rr])),
                             "horizon_attainable": float(np.mean([r["horizon_attainable"] for r in rr])),
                             "mean_complete_quantile": float(np.mean([r["complete_quantile"] for r in rr]))})
    result = {
        "module": "pht_to_passive_uq_bridge", "status": "completed", "config": CONFIG,
        "data_seeds": seeds, "models_and_scales": models, "summary": _summaries(rows, seeds),
        "paired_comparisons": _paired(rows, seeds), "full_information_reference": full_summary,
        "checks": checks,
        "counts": {"unique_cohorts_total": len(full_rows),
                   "unique_cohorts_per_condition": len(seeds) * CONFIG["cohorts_per_seed_and_condition"],
                   "policy_budget_evaluation_rows": len(rows), "actual_acquisition_queries": len(query_rows),
                   "independent_model_data_seeds": len(seeds),
                   "calibration_objects_per_cohort": CONFIG["n_calibration"], "test_objects_per_cohort": 1,
                   "zero_required_horizon_unique_cohorts": sum(r["required_horizon"] == 0 for r in full_rows)},
        "scope": [
            "Saved trained nonlinear PHT clock checkpoints are consumed; no neural fit is performed in this bridge.",
            "A new independent ID fit split supplies a fixed positive scalar scale; calibration and test labels do not fit that scale.",
            "Matched ID and matched future-load-shift pairs are exchangeable conditional on the frozen model/scale. A poor ID-trained predictor can remain conformally valid when both calibration and test share the same shifted law.",
            "ID calibration with shifted test is not exchangeable; its coverage is descriptive and has no 0.9 guarantee.",
            "Adaptive passive acquisition leaves the future-load plan fixed. The evaluator checks U>=S and q_upper>=q_full at every observed step, not only the terminal state.",
            "Only rank_cost and random are run. No beta residual distribution or posterior planning model is assigned to actual PHT prediction errors.",
            "The test outcome is evaluator-only; the required horizon is fixed from the observed test prediction and the frozen scale.",
            "The same cohort is reused by budgets and policies. Cohorts are independent conditional on each saved model; model/scale estimation randomness is summarized with three data-seed replications.",
            "Pooled Wilson intervals are descriptive only because different frozen model groups can have different coverage probabilities; per-seed results and paired differences remain explicit.",
            "Follow-up budget is an individual-duration sum plus setup, not wall-clock fleet waiting time; selector CPU is reported separately.",
            "A zero required horizon is vacuous after clipping L at zero and is handled without acquisition; quantile-target success is separately reported.",
        ],
        "elapsed_seconds": perf_counter() - started,
        "references": ["https://arxiv.org/abs/2103.09763", "https://arxiv.org/abs/2510.12144"],
    }
    if any(value for key, value in checks.items() if key != "checked_states"):
        raise AssertionError(f"Bridge pathwise contract violation: {checks}")
    _write_csv(out / "cohort_trials.csv", rows)
    _write_csv(out / "query_traces.csv", query_rows)
    _write_csv(out / "full_information_reference.csv", full_rows)
    _write_csv(out / "cohort_index.csv", cohort_points)
    (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/v2/bridge"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    parser.add_argument("--cohorts-per-seed", type=int, default=CONFIG["cohorts_per_seed_and_condition"])
    args = parser.parse_args()
    CONFIG["cohorts_per_seed_and_condition"] = args.cohorts_per_seed
    result = run_experiment(args.output, args.seeds)
    print(json.dumps({"status": result["status"], "counts": result["counts"],
                      "checks": result["checks"], "seconds": result["elapsed_seconds"]}, ensure_ascii=False))
