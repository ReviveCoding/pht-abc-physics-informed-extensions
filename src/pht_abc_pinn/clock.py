"""Finite common-policy computation scheduling with actual completion latency.

The declared finite outcome model is intentionally small enough to enumerate.
Every schedule is followed by the same modelwise policy-switch verifier.  A
learned scheduler can waste computation, but cannot bypass that verifier.
"""
from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from .nn import MLP, Standardizer, mse_loss_grad


@dataclass(frozen=True)
class Outcome:
    probabilities: tuple[float, ...]
    search_time: float
    initial_gains: tuple[float, ...]
    gain_decay: tuple[float, ...]


@dataclass(frozen=True)
class Computation:
    outcomes: tuple[Outcome, ...]
    verification_time: float
    commit_time: float
    compatible: bool = True
    cost_rate: float = 0.0

    def validate(self, models):
        if not self.outcomes:
            raise ValueError("A computation needs outcomes.")
        if min(self.verification_time, self.commit_time, self.cost_rate) < 0:
            raise ValueError("Latency and cost must be nonnegative.")
        p = np.asarray([o.probabilities for o in self.outcomes])
        if p.shape != (len(self.outcomes), models) or np.any(p < 0) or not np.allclose(p.sum(axis=0), 1):
            raise ValueError("Outcome probabilities must sum to one for EACH fixed model.")
        for o in self.outcomes:
            if o.search_time < 0 or len(o.initial_gains) != models or len(o.gain_decay) != models:
                raise ValueError("Malformed outcome.")


def evaluate_computation(query, deadline, hazards, verification_at="completion"):
    """Exact expectation in the finite declared law.

    Both continuations share the incumbent's executed prefix.  Conditional
    gains decrease linearly with elapsed physical time.  Failure under that
    common prefix makes subsequent improvement unavailable, so it is weighted
    by exp(-hazard*T).  Computation expenditure is included separately.
    """
    hazards = np.asarray(hazards, dtype=float)
    models = len(hazards)
    query.validate(models)
    if deadline < 0 or np.any(hazards < 0):
        raise ValueError("Invalid physical time parameter.")
    if verification_at not in ("completion", "search"):
        raise ValueError("Unknown verification time.")
    operational = np.zeros(models)
    costs = np.zeros(models)
    unsafe_switches = 0
    accepted = 0
    for outcome in query.outcomes:
        p = np.asarray(outcome.probabilities)
        end_time = outcome.search_time + query.verification_time + query.commit_time
        costs += p * query.cost_rate * min(deadline, end_time)
        check_time = end_time if verification_at == "completion" else outcome.search_time
        checked_gain = np.asarray(outcome.initial_gains) - check_time * np.asarray(outcome.gain_decay)
        actual_gain = np.asarray(outcome.initial_gains) - end_time * np.asarray(outcome.gain_decay)
        switch = end_time <= deadline and query.compatible and np.min(checked_gain) >= 0
        if switch:
            accepted += 1
            unsafe_switches += int(np.min(actual_gain) < -1e-12)
            operational += p * np.exp(-hazards * end_time) * actual_gain
    return {
        "net_gains": operational - costs,
        "operational_gains": operational,
        "compute_costs": costs,
        "unsafe_switches": unsafe_switches,
        "accepted_outcomes": accepted,
    }


def blocking_wait_cost(failure_probability, timeout_probability, failure_loss,
                       success_cost, fallback_cost, computation_cost=0.0):
    """Disjoint failure, alive timeout and alive completion branches.

    This is a separate blocking policy, not the incumbent-compatible async
    computation model above.  Failure losses already incurred cannot be undone
    by later information.  On an alive timeout the declared fallback runs.
    """
    if (min(failure_probability, timeout_probability, failure_loss, success_cost,
            fallback_cost, computation_cost) < 0 or
            failure_probability + timeout_probability > 1):
        raise ValueError("Invalid wait policy probabilities or costs.")
    return (failure_probability * failure_loss + timeout_probability * fallback_cost
            + (1 - failure_probability - timeout_probability) * success_cost + computation_cost)


def mean_independent_score(query, deadline, hazards):
    """Deliberately ignores runtime/gain dependence; a declared baseline."""
    m = len(hazards)
    query.validate(m)
    if not query.compatible:
        return -math.inf
    p = np.asarray([o.probabilities for o in query.outcomes])
    t = np.asarray([o.search_time + query.verification_time + query.commit_time for o in query.outcomes])
    gain = np.asarray([o.initial_gains for o in query.outcomes])
    decay = np.asarray([o.gain_decay for o in query.outcomes])
    mean_t = (p * t[:, None]).sum(axis=0)
    mean_gain = (p * gain).sum(axis=0) - mean_t * (p * decay).sum(axis=0)
    p_ready = (p * (t <= deadline)[:, None]).sum(axis=0)
    expected_cost = query.cost_rate * (p * np.minimum(t, deadline)[:, None]).sum(axis=0)
    estimated = p_ready * np.exp(-np.asarray(hazards) * mean_t) * np.maximum(0, mean_gain) - expected_cost
    return float(estimated.min())


def gain_per_time_score(query, deadline, hazards):
    if not query.compatible:
        return -math.inf
    p = np.asarray([o.probabilities for o in query.outcomes])
    gains = np.asarray([o.initial_gains for o in query.outcomes])
    t = np.asarray([o.search_time + query.verification_time + query.commit_time for o in query.outcomes])
    score = np.maximum(0, (p * gains).sum(axis=0)).min() / max(1e-12, (p * t[:, None]).sum(axis=0).mean())
    return float(score)


def mixture_oracle(gain_matrix):
    """One common randomized computation choice, drawn before execution."""
    gains = np.asarray(gain_matrix, dtype=float)
    n_queries, models = gains.shape
    # No-op is already a row of gain_matrix.  Mixing physical models is NOT done.
    c = np.r_[np.zeros(n_queries), -1.0]
    constraints = np.column_stack([-gains.T, np.ones(models)])
    result = linprog(c, A_ub=constraints, b_ub=np.zeros(models),
                     A_eq=np.array([np.r_[np.ones(n_queries), 0.0]]), b_eq=np.ones(1),
                     bounds=[(0.0, 1.0)] * n_queries + [(None, None)], method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    weights = np.maximum(result.x[:n_queries], 0)
    weights /= weights.sum()
    value = float((weights @ gains).min())
    return value, weights


def computation_features(query, deadline, hazards):
    fields = [deadline, *hazards, query.verification_time, query.commit_time,
              query.cost_rate, float(query.compatible)]
    for o in query.outcomes:
        fields.extend([o.search_time, *o.probabilities, *o.initial_gains, *o.gain_decay])
    return np.asarray(fields, dtype=float)


def generate_cases(n, seed):
    rng = np.random.default_rng(seed)
    cases = []
    for _ in range(n):
        deadline = float(rng.uniform(0.2, 0.8))
        hazards = tuple(float(x) for x in rng.uniform(0.0, 0.2, 2))
        queries = []
        for __ in range(4):
            quality = rng.uniform(0.05, 0.95, 3)
            correlated = bool(rng.integers(0, 2))
            runtime = 0.04 + 0.82 * (quality if correlated else 1 - quality)
            runtime = np.clip(runtime + rng.normal(0, 0.04, 3), 0.02, 0.95)
            gains = 0.015 + 0.38 * quality[:, None] + rng.normal(0, 0.05, (3, 2))
            decay = rng.uniform(0, 0.16, (3, 2))
            base_logits = rng.normal(0, 0.7, (3, 1))
            logits = base_logits + rng.normal(0, 0.3, (3, 2))
            probabilities = np.exp(logits - logits.max(axis=0))
            probabilities /= probabilities.sum(axis=0)
            outcomes = tuple(Outcome(tuple(p), float(t), tuple(g), tuple(d))
                             for p, t, g, d in zip(probabilities, runtime, gains, decay))
            queries.append(Computation(outcomes, float(rng.uniform(0.01, 0.07)),
                                       float(rng.uniform(0.01, 0.03)), bool(rng.random() > 0.1),
                                       float(rng.uniform(0.002, 0.015))))
        cases.append({"deadline": deadline, "hazards": hazards, "queries": queries})
    return cases


def flatten_cases(cases):
    x, y = [], []
    for case in cases:
        for query in case["queries"]:
            x.append(computation_features(query, case["deadline"], case["hazards"]))
            value = evaluate_computation(query, case["deadline"], case["hazards"])
            y.append(float(value["net_gains"].min()))
    return np.asarray(x), np.asarray(y)[:, None]


def _fit_scheduler(train, val, seed):
    x, y = flatten_cases(train)
    xv, yv = flatten_cases(val)
    scaler = Standardizer.fit(x)
    x, xv = scaler.transform(x), scaler.transform(xv)
    target_scaler = Standardizer.fit(y)
    y, yv = target_scaler.transform(y), target_scaler.transform(yv)
    model = MLP(x.shape[1], (32, 32), 1, seed)
    rng = np.random.default_rng(seed + 7000)
    best, selected_step = math.inf, 0
    best_state = model.get_state()
    history = []
    start = time.perf_counter()
    for step in range(1000):
        ids = rng.integers(0, len(x), 128)
        loss = model.train_batch(x[ids], lambda pred: mse_loss_grad(pred, y[ids]), lr=0.002)
        if (step + 1) % 50 == 0 or step == 0:
            validation = float(np.mean((model.predict(xv) - yv) ** 2))
            history.append({"step": step + 1, "train_objective": loss, "validation_normalized_mse": validation})
            if validation < best:
                best, selected_step, best_state = validation, step + 1, model.get_state()
    seconds = time.perf_counter() - start
    model.set_state(best_state)
    return model, scaler, target_scaler, {
        "seed": seed, "training_seconds": seconds, "selected_step": selected_step,
        "validation_normalized_mse": best, "parameters": model.parameter_count, "history": history}


def counterexamples():
    zeros = (0.0,)
    a = Computation((Outcome((0.5,), 0.1, (0.0,), zeros),
                     Outcome((0.5,), 0.9, (0.8,), zeros)), 0, 0)
    b = Computation((Outcome((0.5,), 0.1, (0.8,), zeros),
                     Outcome((0.5,), 0.9, (0.0,), zeros)), 0, 0)
    exact = [float(evaluate_computation(q, 0.5, zeros)["net_gains"][0]) for q in (a, b)]
    independent = [mean_independent_score(q, 0.5, zeros) for q in (a, b)]
    stale = Computation((Outcome((1.0,), 0.04, (0.08,), (1.0,)),), 0.05, 0.01)
    naive = evaluate_computation(stale, 0.2, zeros, verification_at="search")
    complete = evaluate_computation(stale, 0.2, zeros)
    incompatible = Computation(b.outcomes, 0, 0, compatible=False)
    blocked = evaluate_computation(incompatible, 0.5, zeros)
    if not np.allclose(exact, [0, 0.4]) or not np.allclose(independent, [0.2, 0.2]):
        raise AssertionError("Joint completion counterexample failed.")
    if naive["unsafe_switches"] != 1 or complete["unsafe_switches"] != 0:
        raise AssertionError("Stale verification counterexample failed.")
    if np.any(blocked["operational_gains"] != 0):
        raise AssertionError("Incompatible executed prefix was ignored.")
    return {
        "correlated_runtime_gain": {
            "deadline": 0.5, "mean_runtime_A_B": [0.5, 0.5], "mean_gain_A_B": [0.4, 0.4],
            "independence_estimate_A_B": independent, "actual_usable_gain_A_B": exact,
            "mean_only_tie_break": "A", "completion_aware_choice": "B"},
        "stale_verification": {
            "search_time": 0.04, "verification_time": 0.05, "commit_time": 0.01,
            "initial_gain": 0.08, "gain_decay_per_time": 1.0,
            "checked_search_gain": 0.04, "actual_completion_gain": -0.02,
            "naive_realized_operational_gain": float(naive["operational_gains"][0]),
            "corrected_realized_operational_gain": float(complete["operational_gains"][0]),
            "naive_unsafe_switches": naive["unsafe_switches"], "corrected_unsafe_switches": complete["unsafe_switches"]},
        "blocking_wait": {"immediate_replacement_cost": 0.2, "wait_failure_probability": 0.3,
                          "failure_loss": 1.0, "best_possible_wait_policy_cost_lower_bound": 0.3,
                          "computed_wait_cost_lower_bound": blocking_wait_cost(0.3, 0, 1, 0, 0),
                          "wait_with_timeout_cost": blocking_wait_cost(0.3, 0.2, 1, 0.1, 0.2, 0.01),
                          "timeout_case_parameters": {"failure_probability": 0.3, "alive_timeout_probability": 0.2,
                                                      "alive_completion_probability": 0.5, "success_cost": 0.1,
                                                      "fallback_cost": 0.2, "computation_cost": 0.01},
                          "waiting_cannot_be_certified_better": blocking_wait_cost(0.3, 0, 1, 0, 0) > 0.2},
        "incompatible_prefix_is_rejected": True,
    }


def run_experiment(output_dir: Path, seeds: list[int]):
    start = time.perf_counter()
    outdir = Path(output_dir) / "clock"
    outdir.mkdir(parents=True, exist_ok=True)
    train = generate_cases(600, 20261140)
    val = generate_cases(150, 20261141)
    test = generate_cases(240, 20261142)
    xtr, ytr = flatten_cases(train)
    xval, yval = flatten_cases(val)
    xte, yte = flatten_cases(test)
    np.savez_compressed(outdir / "clock_supervised_data.npz", x_train=xtr, y_train=ytr,
                        x_validation=xval, y_validation=yval, x_test=xte, y_test=yte)
    serializable_test = [{"deadline": c["deadline"], "hazards": c["hazards"],
                          "queries": [asdict(q) for q in c["queries"]]} for c in test]
    with open(outdir / "clock_test_cases.json", "w", encoding="utf-8") as f:
        json.dump(serializable_test, f, indent=2, allow_nan=False)
    model_predictions, training, query_predictions = {}, [], []
    inference_timing = []
    for seed in seeds:
        model, scaler, target_scaler, info = _fit_scheduler(train, val, seed)
        training.append(info)
        model.save(outdir / f"clock_scheduler_seed{seed}.npz")
        np.savez_compressed(outdir / f"clock_scheduler_seed{seed}_scaler.npz",
                            mean=scaler.mean, scale=scaler.scale,
                            target_mean=target_scaler.mean, target_scale=target_scaler.scale)
        inference_start = time.perf_counter()
        predictions = target_scaler.inverse_transform(model.predict(scaler.transform(xte)))[:, 0]
        inference_timing.append({"seed": seed, "test_queries": len(xte),
                                 "inference_seconds": time.perf_counter() - inference_start})
        model_predictions[seed] = predictions.reshape(len(test), 4)
        query_predictions.extend({"case": i // 4, "query": i % 4, "seed": seed,
                                  "exact_worst_case_net_gain": float(yte[i, 0]),
                                  "predicted_worst_case_net_gain": float(pred)}
                                 for i, pred in enumerate(predictions))
    raw = []
    oracle_start = time.perf_counter()
    for case_id, case in enumerate(test):
        evaluations = [evaluate_computation(q, case["deadline"], case["hazards"]) for q in case["queries"]]
        # Last row is the common no-computation policy.
        gain_matrix = np.vstack([e["net_gains"] for e in evaluations] + [np.zeros(2)])
        pure_values = gain_matrix.min(axis=1)
        pure_index = int(np.argmax(pure_values))
        pure_oracle = float(pure_values[pure_index])
        mixed_value, mixed_weights = mixture_oracle(gain_matrix)
        if mixed_value + 1e-8 < pure_oracle:
            raise AssertionError("Mixture class must include every pure choice.")
        methods = {
            ("mean_independent", 0): int(np.argmax([mean_independent_score(q, case["deadline"], case["hazards"]) for q in case["queries"]] + [0.0])),
            ("gain_per_time", 0): int(np.argmax([gain_per_time_score(q, case["deadline"], case["hazards"]) for q in case["queries"]] + [0.0])),
            ("completion_oracle", 0): pure_index,
            ("no_computation", 0): 4,
        }
        for seed in seeds:
            methods[("learned_scheduler", seed)] = int(np.argmax([*model_predictions[seed][case_id], 0.0]))
        for (method, seed), chosen in methods.items():
            actual = evaluations[chosen] if chosen < 4 else {
                "operational_gains": np.zeros(2), "compute_costs": np.zeros(2),
                "unsafe_switches": 0, "accepted_outcomes": 0}
            if actual["unsafe_switches"] != 0:
                raise AssertionError("Correct verifier approved a modelwise harmful continuation.")
            value = float(pure_values[chosen])
            raw.append({"case": case_id, "method": method, "seed": seed, "selected_query": chosen,
                        "worst_case_net_gain": value, "pure_oracle_gain": pure_oracle,
                        "regret_to_pure_oracle": max(0.0, pure_oracle - value),
                        "mixture_oracle_gain": mixed_value,
                        "worst_case_operational_gain": float(np.min(actual["operational_gains"])),
                        "max_compute_cost": float(np.max(actual["compute_costs"])),
                        "unsafe_switches": actual["unsafe_switches"],
                        "accepted_outcomes": actual["accepted_outcomes"],
                        "oracle_mixture_nonzero_choices": int(np.sum(mixed_weights > 1e-8))})
    oracle_seconds = time.perf_counter() - oracle_start
    with open(outdir / "clock_policy_cases.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw[0]))
        writer.writeheader()
        writer.writerows(raw)
    with open(outdir / "clock_training.json", "w", encoding="utf-8") as f:
        json.dump(training, f, indent=2, allow_nan=False)
    with open(outdir / "clock_query_predictions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(query_predictions[0]))
        writer.writeheader()
        writer.writerows(query_predictions)
    aggregates = []
    for method in ("no_computation", "gain_per_time", "mean_independent", "learned_scheduler", "completion_oracle"):
        selected = [r for r in raw if r["method"] == method]
        per_seed = []
        for seed in sorted({r["seed"] for r in selected}):
            rows = [r for r in selected if r["seed"] == seed]
            per_seed.append({"seed": seed,
                             "mean_worst_case_net_gain": float(np.mean([r["worst_case_net_gain"] for r in rows])),
                             "mean_regret": float(np.mean([r["regret_to_pure_oracle"] for r in rows]))})
        aggregates.append({
            "method": method, "unique_cases": len(test), "seed_repetitions": len(per_seed),
            "mean_worst_case_net_gain": float(np.mean([r["worst_case_net_gain"] for r in selected])),
            "mean_regret_to_pure_oracle": float(np.mean([r["regret_to_pure_oracle"] for r in selected])),
            "negative_net_gain_fraction": float(np.mean([r["worst_case_net_gain"] < 0 for r in selected])),
            "unsafe_switches": sum(r["unsafe_switches"] for r in selected),
            "per_seed": per_seed})
    result = {
        "status": "completed", "experiment": "Deadline-aware single-computation scheduling",
        "config": {"fixed_models": 2, "queries_per_case": 4, "outcomes_per_query": 3,
                   "train_cases": 600, "validation_cases": 150, "test_cases": 240,
                   "data_seeds": [20261140, 20261141, 20261142], "training_seeds": list(seeds),
                   "steps": 1000, "hidden": [32, 32], "batch_size": 128,
                   "decision_class": "Choose one computation or no-op; common randomization only in LP oracle",
                   "completion_time": "search + verification + commit",
                   "objective": "min over fixed models of expected net improvement, including computation cost",
                   "switch_condition": "Compatible prefix and all model-specific conditional gains >= 0 at completion"},
        "policy_metrics": aggregates, "counterexamples": counterexamples(),
        "mean_pure_oracle_gain": float(np.mean([r["pure_oracle_gain"] for r in raw if r["method"] == "completion_oracle"])),
        "mean_mixture_oracle_gain": float(np.mean([r["mixture_oracle_gain"] for r in raw if r["method"] == "completion_oracle"])),
        "exact_policy_evaluation_and_lp_seconds": oracle_seconds,
        "scheduler_inference_timing": inference_timing,
        "total_training_seconds": float(sum(r["training_seconds"] for r in training)),
        "limitations": [
            "Outcomes, physical hazard and conditional gains are a fully specified synthetic finite model.",
            "The exact completion-aware pure policy is an oracle within a ONE-computation policy class, not a full metareasoning optimum.",
            "The common randomized oracle has a larger class than deterministic schedulers.",
            "NN targets are exact finite-model values. This establishes a working learned scheduling path, not an advantage over cheap exact enumeration.",
            "NN features contain the full synthetic outcome law; uncertainty in that law is not learned in this pilot.",
            "Measured scheduler inference overhead is reported separately and excluded from simulated deadlines and net value; computation cost is charged through min(deadline, completion) regardless of incumbent failure.",
            "The policy-switch check protects operational gains; a poor schedule can still waste computation and have negative NET value.",
            "Finite-model gain evaluations are exact up to floating point; generic simulator-derived gain certification is outside this pilot.",
            "No online hardware or real maintenance decisions are controlled.",
        ],
        "elapsed_seconds": time.perf_counter() - start,
    }
    with open(outdir / "clock_summary.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 29, 47])
    args = parser.parse_args()
    print(json.dumps(run_experiment(args.output, args.seeds), indent=2, allow_nan=False))
