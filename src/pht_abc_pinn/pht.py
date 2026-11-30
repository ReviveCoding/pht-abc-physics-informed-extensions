"""Anchored physical-health-time learning and joint posterior bounds.

This is a controlled synthetic pilot, not a reproduction of the published PHT
LSTM.  The known constitutive clock a(load)=exp(0.7*load) is anchored at load=0.
Only initial damage and a unit-specific damage rate are inferred.  The code
never learns an unconstrained clock and an unconstrained drift simultaneously.
"""
from __future__ import annotations

import csv
import json
import math
import time
from decimal import Decimal, localcontext, ROUND_FLOOR, ROUND_CEILING
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from scipy.optimize import minimize_scalar

from .nn import MLP, Standardizer, sigmoid, mse_loss_grad


DATA_SEED = 20261124
GAMMA = 0.7


def make_data(n: int, seed: int, shifted: bool = False):
    """Independent units; labels and hidden parameters are not input columns."""
    rng = np.random.default_rng(seed)
    times = np.linspace(0, 1, 6)[None, :] * rng.uniform(3, 5, (n, 1))
    loads = rng.uniform(0.7, 1.2, (n, 5)) if shifted else rng.uniform(-0.5, 0.5, (n, 5))
    future_load = rng.uniform(0.7, 1.0, n) if shifted else rng.uniform(-0.4, 0.4, n)
    tau = np.column_stack([np.zeros(n), np.cumsum(np.diff(times, axis=1) * np.exp(GAMMA * loads), axis=1)])
    d0 = rng.uniform(0.05, 0.20, n)
    rate = rng.uniform(0.02, 0.06, n)
    clean = d0[:, None] + rate[:, None] * tau
    noise_sd = 0.01
    observed = clean + rng.normal(0, noise_sd, clean.shape)
    future_speed = np.exp(GAMMA * future_load)
    rul = (1 - clean[:, -1]) / (rate * future_speed)
    if np.any(rul <= 0):
        raise AssertionError("Generator must produce alive units at the forecast origin.")
    return {
        "times": times, "loads": loads, "tau": tau, "future_load": future_load,
        "future_speed": future_speed, "observed": observed, "clean": clean,
        "d0": d0, "rate": rate, "rul": rul,
    }


def features(data, health_coordinate=True):
    coord = data["tau"] if health_coordinate else data["times"]
    # Both models receive the same measured loads and declared future plan.
    return np.column_stack([data["observed"], coord, data["loads"], data["future_load"]])


def physics_readout(output, tau_current, future_speed):
    q = sigmoid(output)
    d0 = 0.3 * q[:, 0]
    rate = 0.01 + 0.08 * q[:, 1]
    rul = ((1 - d0) / rate - tau_current) / future_speed
    return rul, d0, rate, q


def physics_loss_grad(output, tau, observed, future_speed, target_rul,
                      rul_scale, observation_weight=2.0):
    """Analytic derivative of data loss plus physical sensor reconstruction.

    d(t)=d0+rate*tau(t) hard-enforces the physical-time ODE
    d'(t)=rate*exp(GAMMA*load(t)).  No unweighted warped-residual norm is used.
    """
    pred, d0, rate, q = physics_readout(output, tau[:, -1], future_speed)
    n, n_obs = observed.shape
    residual = pred - target_rul
    sensor_residual = d0[:, None] + rate[:, None] * tau - observed
    sensor_scale = 0.1
    loss = np.mean((residual / rul_scale) ** 2)
    loss += observation_weight * np.mean((sensor_residual / sensor_scale) ** 2)
    g_rul = 2 * residual / (n * rul_scale ** 2)
    g_d0 = -g_rul / (rate * future_speed)
    g_rate = -g_rul * (1 - d0) / (rate ** 2 * future_speed)
    g_sensor = 2 * observation_weight * sensor_residual / (n * n_obs * sensor_scale ** 2)
    g_d0 += g_sensor.sum(axis=1)
    g_rate += (g_sensor * tau).sum(axis=1)
    grad = np.column_stack([g_d0 * 0.3 * q[:, 0] * (1 - q[:, 0]),
                            g_rate * 0.08 * q[:, 1] * (1 - q[:, 1])])
    return float(loss), grad


def physical_least_squares(data):
    tau, observed = data["tau"], data["observed"]
    centered_tau = tau - tau.mean(axis=1, keepdims=True)
    centered_y = observed - observed.mean(axis=1, keepdims=True)
    rate = (centered_tau * centered_y).sum(axis=1) / (centered_tau ** 2).sum(axis=1)
    rate = np.clip(rate, 0.01, 0.09)
    d0 = np.clip(observed.mean(axis=1) - rate * tau.mean(axis=1), 0, 0.3)
    rul = np.maximum(0, ((1 - d0) / rate - tau[:, -1]) / data["future_speed"])
    return rul, d0, rate


def physical_time_residual_mse(d0, rate, data):
    """Piecewise-constant load gives an exact interval ODE residual.

    The denominator is total PHYSICAL observation time, not health time.
    """
    damage = np.asarray(d0)[:, None] + np.asarray(rate)[:, None] * data["tau"]
    dt = np.diff(data["times"], axis=1)
    residual = np.diff(damage, axis=1) / dt - np.asarray(rate)[:, None] * np.exp(GAMMA * data["loads"])
    return float(np.sum(dt * residual ** 2) / np.sum(dt))


def residual_scaling_counterexample(scales=(1.0, 10.0, 100.0)):
    """Compute the clock-Jacobian correction on a constant residual.

    r_tau=r_t/a and d_tau=a*dt, hence integral(a*r_tau^2 d_tau)
    equals the physical-time integral.  Dropping a shrinks the objective.
    """
    dt = np.full(64, 1.0 / 64)
    physical_residual = np.ones(64)
    rows = []
    for speed in scales:
        if speed <= 0:
            raise ValueError("A clock speed must be strictly positive.")
        residual_tau = physical_residual / speed
        delta_tau = speed * dt
        rows.append({"clock_scale": float(speed),
                     "physical_norm": float(np.sum(physical_residual ** 2 * dt)),
                     "unweighted_health_norm": float(np.sum(residual_tau ** 2 * delta_tau)),
                     "corrected_health_norm": float(np.sum(speed * residual_tau ** 2 * delta_tau))})
    return rows


def joint_geometry_counterexample():
    """Two equal-prior cells, with the second cell on a likelihood-loss curve."""
    def risk(x):
        # Cell one is L=1, loss=0; cell two is L=x, loss=1-x.
        return x * (1.0 - x) / (1.0 + x)
    optimizer = minimize_scalar(lambda x: -risk(x), bounds=(0.0, 1.0), method="bounded",
                                options={"xatol": 1e-14})
    maximizer = math.sqrt(2.0) - 1.0
    exact = risk(maximizer)
    if not optimizer.success or abs(-optimizer.fun - exact) > 1e-12:
        raise AssertionError("Joint geometry maximum did not match its analytic value.")
    if abs(exact - (3.0 - 2.0 * math.sqrt(2.0))) > 1e-14:
        raise AssertionError("Joint geometry formula is inconsistent.")
    return {
        "prior_cell_masses": [0.5, 0.5], "first_cell": {"likelihood": 1.0, "loss": 0.0},
        "second_cell": "L=x, loss=1-x, 0<=x<=1",
        "joint_risk_formula": "x(1-x)/(1+x)",
        "joint_maximizer": maximizer, "joint_exact_upper": exact,
        "numerically_optimized_upper": float(-optimizer.fun),
        "box_upper": (0.5 * 1.0 * 1.0) / (0.5 * 1.0 + 0.5 * 1.0),
        "replacement_cost": 0.2, "joint_selects_operate": exact < 0.2,
        "sampled_endpoint_hull_invalid_upper": max(risk(0.0), risk(1.0)),
        "sample_hull_coordinates": "(L,L*loss); both sampled endpoint products are zero",
    }


def _fit_one(train, val, model_name, seed, steps=1000):
    is_physics = model_name == "physics_health_mlp"
    use_health = model_name != "time_data_mlp"
    scaler = Standardizer.fit(features(train, use_health))
    x, xv = scaler.transform(features(train, use_health)), scaler.transform(features(val, use_health))
    y_mean, y_scale = float(train["rul"].mean()), float(train["rul"].std())
    model = MLP(x.shape[1], (32, 32), 2 if is_physics else 1, seed)
    rng = np.random.default_rng(seed + 5000)
    best, best_step = math.inf, 0
    best_state = model.get_state()
    history = []
    start = time.perf_counter()
    for step in range(steps):
        ids = rng.integers(0, len(x), 64)
        if is_physics:
            def objective(out):
                return physics_loss_grad(out, train["tau"][ids], train["observed"][ids],
                                         train["future_speed"][ids], train["rul"][ids], y_scale)
        else:
            target = ((train["rul"][ids] - y_mean) / y_scale)[:, None]
            def objective(out):
                return mse_loss_grad(out, target)
        loss = model.train_batch(x[ids], objective, lr=0.003)
        if (step + 1) % 50 == 0 or step == 0:
            out = model.predict(xv)
            pv = physics_readout(out, val["tau"][:, -1], val["future_speed"])[0] if is_physics else out[:, 0] * y_scale + y_mean
            val_rmse = float(np.sqrt(np.mean((np.maximum(0, pv) - val["rul"]) ** 2)))
            history.append({"step": step + 1, "train_objective": loss, "validation_rmse": val_rmse})
            if val_rmse < best:
                best, best_step, best_state = val_rmse, step + 1, model.get_state()
    training_seconds = time.perf_counter() - start
    model.set_state(best_state)
    return model, scaler, y_mean, y_scale, {
        "model": model_name, "seed": seed, "selected_step": best_step,
        "validation_rmse": best, "training_seconds": training_seconds,
        "parameters": model.parameter_count, "history": history,
    }


def _metric(truth, prediction):
    error = prediction - truth
    return {"rmse": float(np.sqrt(np.mean(error ** 2))), "mae": float(np.mean(np.abs(error))),
            "bias": float(error.mean()), "n": int(len(truth))}


def _write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def gaussian_point_enclosure(x, mu, sigma):
    """Outward bounds for exp(-0.5*((x-mu)/sigma)^2).

    Decimal inputs are exact representations of binary64 parameters.  Directed
    division/squaring and one Decimal ulp around exp are used before outward
    binary64 conversion.  Input ranges in this pilot are compact and positive.
    """
    if sigma <= 0 or not all(math.isfinite(v) for v in (x, mu, sigma)):
        raise ValueError("Likelihood inputs must be finite and sigma positive")
    with localcontext() as ctx:
        ctx.prec = 100
        x_dec, mu_dec = Decimal.from_float(float(x)), Decimal.from_float(float(mu))
        larger, smaller = max(x_dec, mu_dec), min(x_dec, mu_dec)
        sd = Decimal.from_float(float(sigma))
        ctx.rounding = ROUND_FLOOR
        distance_lo = larger - smaller
        ratio_lo = distance_lo / sd
        exponent_size_lo = ratio_lo * ratio_lo / Decimal(2)
        ctx.rounding = ROUND_CEILING
        distance_hi = larger - smaller
        ratio_hi = distance_hi / sd
        exponent_size_hi = ratio_hi * ratio_hi / Decimal(2)
        # Decimal.exp is correctly rounded; next_minus/plus cover its rounding.
        low_dec = (-exponent_size_hi).exp().next_minus()
        high_dec = (-exponent_size_lo).exp().next_plus()
    low = max(0.0, math.nextafter(float(low_dec), -math.inf))
    high = min(1.0, math.nextafter(float(high_dec), math.inf))
    return low, high


class GaussianEncloser:
    def __init__(self, mu, sigma):
        self.mu, self.sigma = float(mu), float(sigma)
        self.cache = {}

    def at(self, x):
        key = float(x)
        if key not in self.cache:
            self.cache[key] = gaussian_point_enclosure(key, self.mu, self.sigma)
        return self.cache[key]

    def interval(self, left, right):
        peak = min(max(self.mu, left), right)
        return min(self.at(left)[0], self.at(right)[0]), self.at(peak)[1]


def _up(value):
    return math.nextafter(float(value), math.inf)


def _prepare_cells(edges, threshold, encloser, joint, complement):
    prepared = []
    for left, right in zip(edges[:-1], edges[1:]):
        global_range = encloser.interval(left, right)
        # Uniform continuous prior: interval endpoints have zero prior mass.
        fail_interval = (max(left, threshold), right) if right > threshold else None
        nofail_interval = (left, min(right, threshold)) if left < threshold else None
        if fail_interval is not None and fail_interval[1] <= fail_interval[0]:
            fail_interval = None
        if nofail_interval is not None and nofail_interval[1] <= nofail_interval[0]:
            nofail_interval = None
        event_interval, other_interval = (nofail_interval, fail_interval) if complement else (fail_interval, nofail_interval)
        if joint:
            event_range = encloser.interval(*event_interval) if event_interval else None
            other_range = encloser.interval(*other_interval) if other_interval else None
        else:
            event_range = global_range if event_interval else None
            other_range = global_range if other_interval else None
        prepared.append((right - left, event_range, other_range))
    return prepared


def support_upper(prepared, level):
    total = 0.0
    positive_coefficient = _up(1.0 - level)
    for weight, event_range, other_range in prepared:
        candidates = []
        if event_range:
            candidates.append(_up(positive_coefficient * event_range[1]))
        if other_range:
            candidates.append(_up(-level * other_range[0]))
        maximum = max(candidates)
        # Each cell mass is a rounded endpoint subtraction.  Enclose it in
        # both directions because a negative support value reverses signs.
        mass_upper = _up(weight)
        mass_lower = max(0.0, math.nextafter(weight, -math.inf))
        term = _up((mass_upper if maximum >= 0 else mass_lower) * maximum)
        total = _up(total + term)
    return total


def _probability_upper(prepared, iterations=52):
    low, high = 0.0, 1.0
    for _ in range(iterations):
        middle = (low + high) / 2
        if support_upper(prepared, middle) <= 0:
            high = middle
        else:
            low = middle
    return high


def posterior_bounds(mu, sigma, threshold, n_cells=8, joint=True, edges=None):
    if not (0 < threshold < 1):
        raise ValueError("This pilot requires an interior failure threshold.")
    edges = np.linspace(0, 1, n_cells + 1) if edges is None else np.asarray(edges, dtype=float)
    if edges[0] != 0 or edges[-1] != 1 or np.any(np.diff(edges) <= 0):
        raise ValueError("Cells must partition the fixed uniform prior [0,1].")
    encloser = GaussianEncloser(mu, sigma)
    upper_cells = _prepare_cells(edges, threshold, encloser, joint, complement=False)
    lower_cells = _prepare_cells(edges, threshold, encloser, joint, complement=True)
    upper = _probability_upper(upper_cells)
    lower = max(0.0, math.nextafter(1.0 - _probability_upper(lower_cells), -math.inf))
    return lower, upper, len(encloser.cache)


def exact_posterior_failure(mu, sigma, threshold):
    denominator = ndtr((1 - mu) / sigma) - ndtr(-mu / sigma)
    numerator = ndtr((1 - mu) / sigma) - ndtr((threshold - mu) / sigma)
    return float(numerator / denominator)


def adaptive_posterior_bounds(mu, sigma, threshold, replacement_cost, max_cells=32):
    """Nested prior-cell refinement; scheduler is a declared heuristic."""
    edges = [0.0, 0.5, 1.0]
    trace = []
    while True:
        lo, hi, calls = posterior_bounds(mu, sigma, threshold, joint=True, edges=edges)
        trace.append({"n_cells": len(edges) - 1, "lower": lo, "upper": hi, "exp_points": calls})
        if hi < replacement_cost or lo > replacement_cost or len(edges) - 1 >= max_cells:
            break
        # Favor uncertain likelihood and cells intersecting the decision event.
        enc = GaussianEncloser(mu, sigma)
        priorities = []
        for a, b in zip(edges[:-1], edges[1:]):
            lm, lp = enc.interval(a, b)
            crossing = a < threshold < b
            priorities.append((b - a) * ((lp - lm) + (lp if crossing else 0)))
        j = int(np.argmax(priorities))
        edges.insert(j + 1, (edges[j] + edges[j + 1]) / 2)
    return trace


def certification_experiment(output_dir):
    cases = [(float(mu), sigma, threshold, cost)
             for mu in np.linspace(0.08, 0.92, 12)
             for sigma in (0.12, 0.20)
             for threshold in (0.45, 0.65)
             for cost in (0.2, 0.5)]
    raw, summaries = [], []
    for n_cells in (2, 4, 8, 16, 32):
        for joint in (False, True):
            start = time.perf_counter()
            rows = []
            for case_id, (mu, sigma, threshold, cost) in enumerate(cases):
                truth = exact_posterior_failure(mu, sigma, threshold)
                lo, hi, calls = posterior_bounds(mu, sigma, threshold, n_cells, joint)
                decision = "operate" if hi < cost else "replace" if lo > cost else "unresolved"
                correct = decision == "unresolved" or ((decision == "operate") == (truth < cost))
                included = lo - 5e-13 <= truth <= hi + 5e-13
                if not included or not correct:
                    raise AssertionError("A posterior bound or resolved decision is incorrect.")
                row = {"case": case_id, "method": "joint" if joint else "box",
                       "cells": n_cells, "mu": mu, "sigma": sigma, "failure_threshold": threshold,
                       "replacement_cost": cost, "exact_probability": truth, "lower": lo,
                       "upper": hi, "width": hi - lo, "decision": decision,
                       "valid": int(included), "correct_decision": int(correct), "exp_points": calls}
                rows.append(row)
            raw.extend(rows)
            summaries.append({"method": "joint" if joint else "box", "cells": n_cells,
                              "cases": len(rows), "valid_bounds": sum(r["valid"] for r in rows),
                              "resolved": sum(r["decision"] != "unresolved" for r in rows),
                              "incorrect_resolved": sum(not r["correct_decision"] for r in rows),
                              "mean_width": float(np.mean([r["width"] for r in rows])),
                              "mean_exp_points": float(np.mean([r["exp_points"] for r in rows])),
                              "total_seconds": time.perf_counter() - start})
    _write_csv(output_dir / "pht_posterior_cases.csv", raw)
    adaptive = []
    for case_id, (mu, sigma, threshold, cost) in enumerate(cases[:24]):
        trace = adaptive_posterior_bounds(mu, sigma, threshold, cost)
        for prev, nxt in zip(trace, trace[1:]):
            if nxt["lower"] < prev["lower"] - 1e-12 or nxt["upper"] > prev["upper"] + 1e-12:
                raise AssertionError("Nested refinement widened a bound.")
        adaptive.append({"case": case_id, "trace": trace})
    with open(output_dir / "pht_adaptive_traces.json", "w", encoding="utf-8") as f:
        json.dump(adaptive, f, indent=2, allow_nan=False)
    return {
        "reference": "Uniform prior theta in [0,1], y=theta+Gaussian noise, failure iff theta>threshold",
        "enclosure": "Analytic Gaussian extrema with directed Decimal interval arithmetic; support bisection",
        "reference_integral": "Gaussian CDF ratio, evaluated in float64; inclusion tolerance 5e-13",
        "summaries": summaries,
        "joint_geometry_counterexample": joint_geometry_counterexample(),
        "adaptive_cases": len(adaptive), "adaptive_scheduler": "likelihood/event heuristic, not a trained NN",
    }


def run_experiment(output_dir: Path, seeds: list[int]):
    start = time.perf_counter()
    outdir = Path(output_dir) / "pht"
    outdir.mkdir(parents=True, exist_ok=True)
    train = make_data(480, DATA_SEED)
    val = make_data(160, DATA_SEED + 1)
    tests = {"id": make_data(500, DATA_SEED + 2), "load_shift": make_data(500, DATA_SEED + 3, True)}
    for split, data in {"train": train, "validation": val, **tests}.items():
        np.savez_compressed(outdir / f"pht_data_{split}.npz", **data)
    rows, training_rows, raw_predictions = [], [], []
    for model_name in ("time_data_mlp", "health_data_mlp", "physics_health_mlp"):
        for seed in seeds:
            model, scaler, mean, scale, training = _fit_one(train, val, model_name, seed)
            training_rows.append(training)
            model.save(outdir / f"pht_{model_name}_seed{seed}.npz")
            np.savez_compressed(outdir / f"pht_{model_name}_seed{seed}_scaler.npz",
                                mean=scaler.mean, scale=scaler.scale, target_mean=mean, target_scale=scale)
            for split, data in tests.items():
                infer_start = time.perf_counter()
                x = scaler.transform(features(data, model_name != "time_data_mlp"))
                prediction = model.predict(x)
                if model_name == "physics_health_mlp":
                    pred, d0, rate, _ = physics_readout(prediction, data["tau"][:, -1], data["future_speed"])
                else:
                    pred = prediction[:, 0] * scale + mean
                pred = np.maximum(0, pred)
                inference_seconds = time.perf_counter() - infer_start
                # Evaluation-only truth and diagnostic reconstruction are outside
                # inference timing, consistently with physical least squares.
                if model_name == "physics_health_mlp":
                    rate_rmse = float(np.sqrt(np.mean((rate - data["rate"]) ** 2)))
                    reconstructed = d0[:, None] + rate[:, None] * data["tau"]
                    clean_sensor_rmse = float(np.sqrt(np.mean((reconstructed - data["clean"]) ** 2)))
                    ode_residual = physical_time_residual_mse(d0, rate, data)
                else:
                    rate_rmse, clean_sensor_rmse = None, None
                    ode_residual = None
                row = {"model": model_name, "seed": seed, "split": split,
                       **_metric(data["rul"], pred), "rate_rmse": rate_rmse,
                       "clean_sensor_rmse": clean_sensor_rmse, "physical_time_ode_residual_mse": ode_residual,
                       "inference_seconds": inference_seconds}
                rows.append(row)
                raw_predictions.extend({"model": model_name, "seed": seed, "split": split, "unit": i,
                                        "truth_rul": float(y), "predicted_rul": float(p)}
                                       for i, (y, p) in enumerate(zip(data["rul"], pred)))
    for split, data in tests.items():
        infer_start = time.perf_counter()
        pred, d0, rate = physical_least_squares(data)
        inference_seconds = time.perf_counter() - infer_start
        reconstructed = d0[:, None] + rate[:, None] * data["tau"]
        rows.append({"model": "physical_least_squares", "seed": 0, "split": split,
                     **_metric(data["rul"], pred),
                     "rate_rmse": float(np.sqrt(np.mean((rate - data["rate"]) ** 2))),
                     "clean_sensor_rmse": float(np.sqrt(np.mean((reconstructed - data["clean"]) ** 2))),
                     "physical_time_ode_residual_mse": physical_time_residual_mse(d0, rate, data),
                     "inference_seconds": inference_seconds})
        raw_predictions.extend({"model": "physical_least_squares", "seed": 0, "split": split, "unit": i,
                                "truth_rul": float(y), "predicted_rul": float(p)}
                               for i, (y, p) in enumerate(zip(data["rul"], pred)))
    _write_csv(outdir / "pht_metrics_by_seed.csv", rows)
    _write_csv(outdir / "pht_predictions.csv", raw_predictions)
    with open(outdir / "pht_training.json", "w", encoding="utf-8") as f:
        json.dump(training_rows, f, indent=2, allow_nan=False)
    aggregates = []
    for model_name in ("time_data_mlp", "health_data_mlp", "physics_health_mlp", "physical_least_squares"):
        for split in tests:
            selected = [r for r in rows if r["model"] == model_name and r["split"] == split]
            aggregates.append({"model": model_name, "split": split,
                               "rmse_mean": float(np.mean([r["rmse"] for r in selected])),
                               "rmse_seed_sd": float(np.std([r["rmse"] for r in selected], ddof=1)) if len(selected) > 1 else 0.0,
                               "mae_mean": float(np.mean([r["mae"] for r in selected])),
                               "seeds": len(selected), "units_per_seed": 500})
    certification = certification_experiment(outdir)
    result = {
        "status": "completed", "experiment": "PHT anchored synthetic learning and analytic posterior enclosures",
        "config": {"data_seed": DATA_SEED, "seeds": list(seeds), "n_train": 480, "n_validation": 160,
                   "n_test_per_regime": 500, "steps": 1000, "batch_size": 64, "hidden": [32, 32],
                   "gamma_fixed": GAMMA, "clock_anchor": "a(0)=1",
                   "architecture": "Two latent physical parameters with known positive load clock",
                   "physics_loss": "Hard ODE readout plus sensor reconstruction; physical-time law enforced",
                   "data_source": "Fully synthetic independent-unit generator; no real fleet data",
                   "inference_timing_scope": "Supplied observed data through feature scaling, prediction and readout; excludes test truth and error diagnostics.",
                   "validation_selection": "Lowest ID validation RUL RMSE every 50 steps; no test tuning"},
        "learning_metrics": aggregates, "metrics_by_seed": rows,
        "total_training_seconds": float(sum(r["training_seconds"] for r in training_rows)),
        "certification": certification,
        "contract_checks": {
            "clock_anchor": math.exp(GAMMA * 0) == 1,
            "observed_units_alive": all(bool(np.all(d["rul"] > 0)) for d in [train, val, *tests.values()]),
            "distinct_split_generator_seeds": True,
            "joint_support_uses_no_sampled_convex_hull": True,
            "warped_residual_unweighted_can_shrink_without_physical_improvement":
                residual_scaling_counterexample(),
        },
        "limitations": [
            "This MLP pilot is not an empirical reproduction of the original three-stage PHT LSTM.",
            "Known correct constitutive physics, fixed noise and planned constant future load are favorable assumptions.",
            "Health-coordinate data-only and physics-readout models differ in functional structure, not only one loss weight.",
            "Seed standard deviations reflect initialization/optimization on a fixed independently generated dataset.",
            "Exact physical least squares is a strong baseline and may outperform every NN.",
            "Numerical posterior bounds concern a separate scalar Gaussian reference model; they do not certify the learned RUL network or true-model calibration.",
            "Adaptive trace exp_points counts one bound evaluation only, not cumulative refinement or cell-priority evaluations.",
            "Adaptive cell priority is heuristic; learned certification scheduling is not evaluated.",
        ],
        "elapsed_seconds": time.perf_counter() - start,
    }
    with open(outdir / "pht_summary.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 29, 47])
    args = parser.parse_args()
    print(json.dumps(run_experiment(args.output, args.seeds), indent=2, allow_nan=False))
