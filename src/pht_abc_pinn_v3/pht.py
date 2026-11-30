"""Matched PHT-proxy inference, clock evidence and deployment alignment.

This module is a synthetic mechanism experiment. It does not implement the
published three-stage LSTM PHT or claim real-data/counterfactual coverage.
All posterior components use the same normalized, training-only nuisance prior.
The history likelihood appears once. Model-conditioned numerical integration is
not an additional learned prior and preserves each component's evidence.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import logsumexp

from pht_abc_pinn.nn import MLP, Standardizer, mse_loss_grad
from pht_abc_pinn_v2.pht import (
    Observations, PopulationPrior, NeuralClock, PHYSICAL_D, PHYSICAL_K,
    HORIZONS, exposure, generate_data, nominal_clock, generator_clock,
    physical_predict, fit_parametric_clock, estimate_training_prior,
    _event_aligned_k_rule, _normal_interval_mass,
)

CONDITIONS = ("id", "noisy", "heldout_load", "heldout_noisy", "future_load_shift")
INITIALIZATIONS = (11, 29)
LAWS = ("known_correct", "nonlinear_clock")


def _prior_terms(bounds, mean, sd):
    if not np.isfinite(bounds).all() or bounds[1] <= bounds[0]:
        raise ValueError("Prior support must be finite and ordered.")
    if mean is None and sd is None:
        return 0., 0., -math.log(bounds[1] - bounds[0])
    if mean is None or sd is None or not np.isfinite(mean) or not np.isfinite(sd) or sd <= 0:
        raise ValueError("Gaussian prior requires finite mean and positive SD.")
    mass = float(_normal_interval_mass((bounds[0] - mean) / sd, (bounds[1] - mean) / sd))
    if mass <= 0:
        raise ValueError("Prior truncation mass is numerically zero.")
    precision = 1 / sd ** 2
    return precision, mean * precision, -math.log(sd * math.sqrt(2 * math.pi) * mass)


def posterior_with_evidence(obs: Observations, clock, prior: PopulationPrior,
                            horizons=HORIZONS, order=128, cap=100.):
    """Integrate normalized L(history, alive | d,k,clock) p_train(d,k).

    Analytic conditional-d integration and event-aligned k quadrature give the
    evidence, mean, capped mean and CDF. Positive k support makes the reported
    mean finite in this declared synthetic model. This is numerical quadrature,
    not a directed-rounding probability certificate.
    """
    if prior.k_bounds[0] <= 0 or cap <= 0 or not np.isfinite(cap):
        raise ValueError("Finite mean needs positive declared k_min and positive cap.")
    if order < 1 or obs.noise_sd <= 0 or any(h < 0 or not np.isfinite(h) for h in horizons):
        raise ValueError("Invalid quadrature, noise or horizon.")
    tau = exposure(obs, clock)
    speed = np.asarray(clock(obs.future_load))
    if np.any(speed <= 0) or not np.isfinite(speed).all():
        raise ValueError("Future speed must be positive and finite.")
    pd, nd, logzd = _prior_terms(prior.d_bounds, prior.d_mean, prior.d_sd)
    pk, nk, logzk = _prior_terms(prior.k_bounds, prior.k_mean, prior.k_sd)
    sigma2 = obs.noise_sd ** 2
    nobs = obs.sensor.shape[1]
    ad = nobs / sigma2 + pd
    conditional_sd = 1 / math.sqrt(ad)
    prior_constant = (0. if prior.d_mean is None else pd * prior.d_mean ** 2)
    prior_constant += (0. if prior.k_mean is None else pk * prior.k_mean ** 2)
    outputs = {name: [] for name in ("rul", "capped_rul", "failure_probability",
                                    "log_evidence", "mean_remaining_exposure", "node_count")}
    for i in range(len(obs)):
        cross = float(tau[i].sum() / sigma2)
        yd = float(obs.sensor[i].sum() / sigma2 + nd)
        ak = float(tau[i] @ tau[i] / sigma2 + pk)
        yk = float(tau[i] @ obs.sensor[i] / sigma2 + nk)
        am = ak - cross * cross / ad
        ym = yk - cross * yd / ad
        if am <= 0:
            raise ValueError("Posterior precision is not positive.")
        km, ks = ym / am, 1 / math.sqrt(am)
        ci, cs = yd / ad, cross / ad
        boundary = [((yk - cross * d) / ak, 1 / math.sqrt(ak)) for d in prior.d_bounds]
        alive_precision = ak - 2 * tau[i, -1] * cross + tau[i, -1] ** 2 * ad
        if alive_precision > 0:
            alive_numerator = tau[i, -1] * (ad - yd) + yk - cross
            boundary.append((alive_numerator / alive_precision, 1 / math.sqrt(alive_precision)))
        k, weights, _ = _event_aligned_k_rule(
            prior.k_bounds, km, ks, ci, cs, conditional_sd, prior.d_bounds,
            tau[i, -1], speed[i], [*horizons, cap], order, boundary)
        md = ci - cs * k
        upper = np.minimum(prior.d_bounds[1], 1 - k * tau[i, -1])
        lower = np.full_like(k, prior.d_bounds[0])
        alive = upper > lower

        def integral(lo, hi):
            a, b = (lo - md) / conditional_sd, (hi - md) / conditional_sd
            valid = hi > lo
            mass = np.where(valid, _normal_interval_mass(a, b), 0.)
            first = md * mass + conditional_sd / math.sqrt(2 * math.pi) * (
                np.exp(-.5 * a * a) - np.exp(-.5 * b * b))
            return mass, np.where(valid, first, 0.)

        mass, first = integral(lower, upper)
        peak = float(np.clip(km, *prior.k_bounds))
        log_kernel = -.5 * ((k - km) ** 2 - (peak - km) ** 2) * am
        kw = weights * np.exp(log_kernel)
        zscaled = float(kw @ mass)
        if zscaled <= 0 or not np.isfinite(zscaled):
            raise FloatingPointError("Numerically vanishing posterior evidence.")
        budget_first = (mass - first) / k - tau[i, -1] * mass
        budget = float(kw @ budget_first / zscaled)
        rul = budget / speed[i]
        cut = np.clip(1 - k * (tau[i, -1] + speed[i] * cap), lower, np.maximum(lower, upper))
        short_mass, short_first = integral(cut, upper)
        capped_first = cap * (mass - short_mass) + (
            (1 - k * tau[i, -1]) * short_mass - short_first) / (k * speed[i])
        capped = float(kw @ capped_first / zscaled)
        failure = []
        for h in horizons:
            threshold = np.maximum(lower, 1 - k * (tau[i, -1] + speed[i] * h))
            fail_mass, _ = integral(threshold, upper)
            failure.append(float(np.clip(kw @ fail_mass / zscaled, 0., 1.)))
        constant = -.5 * nobs * math.log(2 * math.pi * sigma2) + logzd + logzk
        constant -= .5 * (float(obs.sensor[i] @ obs.sensor[i]) / sigma2 + prior_constant)
        constant += .5 * (yd * yd / ad + ym * ym / am)
        log_evidence = constant + .5 * math.log(2 * math.pi / ad)
        log_evidence += -.5 * (peak - km) ** 2 * am + math.log(zscaled)
        outputs["rul"].append(rul)
        outputs["capped_rul"].append(capped)
        outputs["failure_probability"].append(failure)
        outputs["log_evidence"].append(log_evidence)
        outputs["mean_remaining_exposure"].append(budget)
        outputs["node_count"].append(len(k))
    return {key: np.asarray(value) for key, value in outputs.items()}


def mix_components(components, model_prior=None, evidence_weighted=True):
    """Finite, frozen clock library; within-model histories are used once."""
    if not components:
        raise ValueError("At least one posterior component is required.")
    m = len(components)
    p = np.full(m, 1 / m) if model_prior is None else np.asarray(model_prior, float)
    if p.shape != (m,) or np.any(p <= 0) or not np.isfinite(p).all():
        raise ValueError("Model priors must be finite and strictly positive.")
    p = p / p.sum()
    logz = np.column_stack([c["log_evidence"] for c in components])
    logw = np.log(p)[None, :] + (logz if evidence_weighted else np.zeros_like(logz))
    weights = np.exp(logw - logsumexp(logw, axis=1, keepdims=True))
    result = {"weights": weights}
    for key in ("rul", "capped_rul", "failure_probability"):
        values = np.stack([c[key] for c in components], axis=1)
        w = weights if values.ndim == 2 else weights[:, :, None]
        result[key] = np.sum(w * values, axis=1)
    result["log_evidence"] = logsumexp(logz + np.log(p)[None, :], axis=1)
    return result


def profile_information(times, loads, d0=.12, rate=.04, gamma=.7, noise_sd=.01,
                        future_load=0.):
    """Local Gaussian information for (d0, rate, gamma), with nuisance profile.

    The null-space test is the existence of a target-changing null direction;
    a coordinate-dependent null norm is reported only as a numerical diagnostic.
    No prior curvature is added to data information.
    """
    times, loads = np.asarray(times, float), np.asarray(loads, float)
    if times.ndim != 1 or loads.shape != (len(times) - 1,) or np.any(np.diff(times) <= 0):
        raise ValueError("One past load per increasing time interval is required.")
    dt, speed = np.diff(times), np.exp(gamma * loads)
    tau = np.r_[0., np.cumsum(dt * speed)]
    derivative = np.r_[0., np.cumsum(dt * speed * loads)]
    x = np.column_stack((np.ones(len(times)), tau))
    j = rate * derivative
    residual_j = j - x @ np.linalg.lstsq(x, j, rcond=None)[0]
    profile = float(residual_j @ residual_j / noise_sd ** 2)
    design = np.column_stack((x, j)) / noise_sd
    info = design.T @ design
    _, singular, vt = np.linalg.svd(design, full_matrices=True)
    rank = int(np.count_nonzero(singular > singular[0] * 1e-10)) if len(singular) else 0
    future_speed = math.exp(gamma * future_load)
    rul = ((1 - d0) / rate - tau[-1]) / future_speed
    gradient = np.array([-1 / (rate * future_speed),
                         -(1 - d0) / (rate ** 2 * future_speed),
                         -derivative[-1] / future_speed - rul * future_load])
    null = vt[rank:].T
    null_component = float(np.linalg.norm(null.T @ gradient)) if null.size else 0.
    identifiable = null_component <= 1e-9 * max(1., float(np.linalg.norm(gradient)))
    # Use the identical retained design singular directions for the range test
    # and variance. Independently thresholding I=design.T@design would square
    # the condition number and could silently remove an identifiable weak mode.
    variance = float(np.sum(((vt[:rank] @ gradient) / singular[:rank]) ** 2)) if identifiable else None
    return {"profile_clock_information": profile, "full_information_rank": rank,
            "target_locally_identifiable": bool(identifiable), "target_local_variance": variance,
            "null_gradient_norm_diagnostic_only": null_component,
            "singular_values": singular.tolist(), "rul": float(rul)}


def piecewise_rul(exposure_budget, durations, rates, tail_rate=1.):
    """Inverse cumulative exposure, including failure inside any segment."""
    durations, rates = np.asarray(durations, float), np.asarray(rates, float)
    if durations.shape != rates.shape or np.any(durations < 0) or np.any(rates <= 0) or tail_rate <= 0:
        raise ValueError("Invalid schedule.")
    budget = np.maximum(0., np.asarray(exposure_budget, float)).copy()
    remaining = budget.copy()
    elapsed = np.zeros_like(budget)
    active = remaining > 0
    for duration, rate in zip(durations, rates):
        used = np.minimum(remaining, duration * rate)
        elapsed += np.where(active, used / rate, 0.)
        remaining -= used
        active = remaining > 1e-14
    return elapsed + remaining / tail_rate


def probe_then_plan_rul(exposure_budget, probe_duration, probe_rate, plan_rate):
    if probe_duration < 0 or probe_rate <= 0 or plan_rate <= 0:
        raise ValueError("Invalid probe or future-plan rate.")
    b = np.maximum(0., np.asarray(exposure_budget, float))
    survives = b > probe_duration * probe_rate
    result = np.where(survives, probe_duration + (b - probe_duration * probe_rate) / plan_rate,
                      b / probe_rate)
    return result, survives


def paired_plan_bounds(obs, clocks, prior, load_a=-.35, load_b=.35):
    """Shared full model-set contrast versus subtraction of marginal ranges.

    Constant-load plans describe stress scenarios, not an equal-service policy
    optimization. Bounds depend on the declared finite clocks and parameter box.
    They are not calibrated counterfactual intervals.
    """
    deltas, avals, bvals = [], [], []
    for clock in clocks:
        current = exposure(obs, clock)[:, -1]
        budget_low = np.maximum(0., (1 - prior.d_bounds[1]) / prior.k_bounds[1] - current)
        budget_high = np.maximum(0., (1 - prior.d_bounds[0]) / prior.k_bounds[0] - current)
        budget = np.column_stack((budget_low, budget_high))
        ra, rb = budget / float(clock(np.asarray([load_a]))[0]), budget / float(clock(np.asarray([load_b]))[0])
        avals.append(ra); bvals.append(rb); deltas.append(ra - rb)
    aa, bb, dd = np.concatenate(avals, axis=1), np.concatenate(bvals, axis=1), np.concatenate(deltas, axis=1)
    return {"paired_lower": dd.min(axis=1), "paired_upper": dd.max(axis=1),
            "independent_lower": aa.min(axis=1) - bb.max(axis=1),
            "independent_upper": aa.max(axis=1) - bb.min(axis=1)}


@dataclass
class ScaledRegressor:
    net: MLP
    xscale: Standardizer
    ymean: np.ndarray
    yscale: np.ndarray

    def predict(self, x):
        return self.net.predict(self.xscale.transform(x)) * self.yscale + self.ymean

    def save(self, path):
        self.net.save(path)
        np.savez_compressed(Path(path).with_name(Path(path).stem + "_scaler.npz"),
                            xmean=self.xscale.mean, xscale=self.xscale.scale,
                            ymean=self.ymean, yscale=self.yscale)


def fit_regressor(x, y, xv, yv, seed, steps=600):
    x, y, xv, yv = map(lambda a: np.asarray(a, float), (x, y, xv, yv))
    if y.ndim == 1: y = y[:, None]
    if yv.ndim == 1: yv = yv[:, None]
    scaler = Standardizer.fit(x)
    ymean, yscale = y.mean(axis=0), np.maximum(y.std(axis=0), 1e-6)
    xx, vv = scaler.transform(x), scaler.transform(xv)
    yy, vy = (y - ymean) / yscale, (yv - ymean) / yscale
    net = MLP(x.shape[1], (24, 16), y.shape[1], seed)
    rng = np.random.default_rng(seed + 5000)
    best, selected, state = math.inf, 0, net.get_state()
    start = perf_counter()
    history = []
    for step in range(steps):
        ids = rng.integers(0, len(x), 64)
        net.train_batch(xx[ids], lambda out: mse_loss_grad(out, yy[ids]), lr=.003)
        if step == 0 or (step + 1) % 25 == 0:
            error = float(np.mean((net.predict(vv) - vy) ** 2))
            history.append({"step": step + 1, "validation_scaled_mse": error})
            if error < best:
                best, selected, state = error, step + 1, net.get_state()
    net.set_state(state)
    return ScaledRegressor(net, scaler, ymean, yscale), {
        "steps": steps, "selected_step": selected, "validation_scaled_mse": best,
        "training_seconds": perf_counter() - start, "history": history,
        "parameter_count": net.parameter_count}


def sensor_features(obs):
    """Only recorded sensors and timestamps; no hidden clock or future sensor."""
    return np.column_stack((obs.sensor, obs.times))


def head_features(obs, health):
    return np.column_stack((obs.sensor, obs.future_load, np.asarray(health).reshape(-1)))


def conformal_quantile(scores, alpha=.1):
    scores = np.asarray(scores, float)
    k = math.ceil((len(scores) + 1) * (1 - alpha))
    return float(np.sort(scores)[k - 1]) if k <= len(scores) else math.inf


def alignment_experiment(output_dir, seeds):
    """Split A encoder, B head, C completed-pipeline calibration, E evaluation.

    The clean reference exposure used as teacher labels is an explicitly
    privileged synthetic proxy, not the published reference-LSTM construction.
    Both head-selection rules evaluate the real sensor-only deployment inputs.
    """
    rows, details, predictions, splits = [], [], {}, []
    for seed in seeds:
        base = 10_000_000 + int(seed) * 1000
        datasets = {name: generate_data(n, base + offset, "nonlinear_clock")
                    for name, n, offset in (("A", 320, 1), ("A_validation", 120, 2),
                                           ("B", 320, 3), ("B_validation", 120, 4), ("C", 159, 5))}
        tests = {condition: generate_data(160, base + 10 + i, "nonlinear_clock", condition)
                 for i, condition in enumerate(CONDITIONS)}
        splits.append({"data_seed": seed, "generator_seed_by_split": {name: base + offset
            for name, offset in (("A", 1), ("A_validation", 2), ("B", 3), ("B_validation", 4), ("C", 5))},
            "evaluation_seed_by_condition": {c: base + 10 + i for i, c in enumerate(CONDITIONS)}})
        a, at = datasets["A"]; av, avt = datasets["A_validation"]
        b, bt = datasets["B"]; bv, bvt = datasets["B_validation"]
        c, ct = datasets["C"]
        for init in INITIALIZATIONS:
            encoder, enc_info = fit_regressor(sensor_features(a), np.log(at.tau[:, -1]),
                sensor_features(av), np.log(avt.tau[:, -1]), init)
            encoder.save(output_dir / "models" / f"encoder_{seed}_{init}.npz")
            predict_health = lambda ob: np.exp(np.clip(encoder.predict(sensor_features(ob))[:, 0], -10., 10.))
            hb, hv, hc = predict_health(b), predict_health(bv), predict_health(c)
            details.append({"data_seed": seed, "init": init, "component": "sensor_encoder", **enc_info})
            for method in ("teacher_train_sensor_deploy", "sensor_train_sensor_deploy"):
                train_health = bt.tau[:, -1] if method.startswith("teacher") else hb
                head, head_info = fit_regressor(head_features(b, train_health), bt.rul,
                    head_features(bv, hv), bvt.rul, init)
                head.save(output_dir / "models" / f"head_{seed}_{init}_{method}.npz")
                details.append({"data_seed": seed, "init": init, "component": method, **head_info})
                cpred = np.maximum(0., head.predict(head_features(c, hc))[:, 0])
                q = conformal_quantile(cpred - ct.rul)
                predictions[f"s{seed}_i{init}_{method}_calibration_prediction"] = cpred
                predictions[f"s{seed}_i{init}_calibration_truth"] = ct.rul
                for condition, (ob, tr) in tests.items():
                    t0 = perf_counter()
                    health = predict_health(ob)
                    pred = np.maximum(0., head.predict(head_features(ob, health))[:, 0])
                    seconds = perf_counter() - t0
                    lower = np.maximum(0., pred - q)
                    rows.append({"data_seed": seed, "initialization_seed": init, "condition": condition,
                        "method": method, "rmse": float(np.sqrt(np.mean((pred - tr.rul) ** 2))),
                        "mae": float(np.mean(np.abs(pred - tr.rul))), "n_test": len(ob),
                        "health_proxy_rmse": float(np.sqrt(np.mean((health - tr.tau[:, -1]) ** 2))),
                        "calibrated_lower_coverage": float(np.mean(tr.rul >= lower)),
                        "mean_lower_bound": float(lower.mean()), "calibration_q": q,
                        "inference_seconds": seconds,
                        "exchangeable_with_calibration": condition == "id"})
                    key = f"s{seed}_i{init}_{method}_{condition}"
                    predictions[key + "_prediction"] = pred
                    predictions[key + "_lower"] = lower
                    predictions[key + "_truth"] = tr.rul
    np.savez_compressed(output_dir / "alignment_predictions.npz", **predictions)
    _csv(output_dir / "alignment_metrics.csv", rows)
    (output_dir / "alignment_training.json").write_text(json.dumps(details, indent=2))
    return {"aggregate": _aggregate(rows, ["condition", "method"],
        ["rmse", "mae", "calibrated_lower_coverage", "mean_lower_bound", "health_proxy_rmse"]),
        "raw_metrics": rows, "splits": splits,
        "protocol": {"A": 320, "A_validation": 120, "B": 320, "B_validation": 120,
                     "C": 159, "E_per_condition": 160, "steps_per_network": 600,
                     "teacher_reference": "true cumulative exposure supplied only as synthetic training label",
                     "selection": "both heads selected using deployment sensor-only inputs on B_validation",
                     "calibration": "fresh C split after encoder and head are completely frozen",
                     "limitations": "not an LSTM, original PHT or a longitudinal prefix-monotonicity result"}}


def _aggregate(rows, keys, metrics):
    result = []
    groups = sorted({tuple(r[k] for k in keys) for r in rows})
    for group in groups:
        subset = [r for r in rows if tuple(r[k] for k in keys) == group]
        seeds = sorted({r["data_seed"] for r in subset})
        record = dict(zip(keys, group)); record["independent_data_seeds"] = len(seeds)
        for metric in metrics:
            values = [np.mean([r[metric] for r in subset if r["data_seed"] == seed]) for seed in seeds]
            record[metric + "_mean"] = float(np.mean(values))
            record[metric + "_seed_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.
        result.append(record)
    return result


def _csv(path, rows):
    if not rows: return
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def identifiability_diagnostics():
    times = np.linspace(0., 3., 8)
    cases = {
        "two_observations": profile_information(np.array([0., 3.]), np.array([.3]), future_load=.9),
        "constant_past_same_future": profile_information(times, np.full(7, .3), future_load=.3),
        "constant_past_shifted_future": profile_information(times, np.full(7, .3), future_load=.9),
        "varying_past_shifted_future": profile_information(times, np.linspace(-.5, .5, 7), future_load=.9),
    }
    # Equal multiset of loads, segment durations and total work over four units
    # of time; only ordering differs. Cumulative exposures cross, so lifetime
    # ordering changes with the remaining exposure budget.
    loads_a, loads_b = np.array([-.5, .5, .5, -.5]), np.array([.5, -.5, -.5, .5])
    budgets = np.linspace(.05, 6., 300)
    ra = piecewise_rul(budgets, np.ones(4), nominal_clock(loads_a), 1.)
    rb = piecewise_rul(budgets, np.ones(4), nominal_clock(loads_b), 1.)
    probe_budget = np.array([.1, 1., 3.])
    probe, survives = probe_then_plan_rul(probe_budget, .5, 2., 1.)
    return {"local_information": cases,
        "equal_work_schedule_order": {"loads_a": loads_a.tolist(), "loads_b": loads_b.tolist(),
            "same_multiset_and_duration": True, "positive_contrast_count": int(np.sum(ra - rb > 1e-10)),
            "negative_contrast_count": int(np.sum(ra - rb < -1e-10)),
            "minimum_contrast": float((ra - rb).min()), "maximum_contrast": float((ra - rb).max()),
            "meaning": "constructed same-model scenario result, not observed causal evidence"},
        "probe_changes_target": {"exposure_budget": probe_budget.tolist(),
            "no_probe_rul": probe_budget.tolist(), "probe_then_plan_rul": probe.tolist(),
            "survives_probe": survives.tolist(), "probe_duration": .5, "probe_rate": 2., "plan_rate": 1.},
        "duplicate_history_normal_example": {"prior_mean": 0., "prior_variance": 1.,
            "observation": 1., "noise_variance": 1., "correct_mean": .5, "correct_variance": .5,
            "double_used_history_mean": 2 / 3, "double_used_history_variance": 1 / 3}}


def run_experiment(output_dir, seeds):
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "models").mkdir(exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    start = perf_counter()
    rows, training, provenance, plan_rows, audits = [], [], [], [], []
    arrays = {}
    n = 80
    for seed in seeds:
        for li, law in enumerate(LAWS):
            base = int(seed) * 1000 + li * 100
            train, _ = generate_data(320, base + 1, law)
            parametric, param_info = fit_parametric_clock(train)
            prior_start = perf_counter()
            prior = estimate_training_prior(train, nominal_clock)
            training.append({"data_seed": seed, "law": law, "parametric_clock": param_info,
                             "shared_prior": prior.__dict__, "prior_fit_seconds": perf_counter() - prior_start})
            clocks = {"nominal": nominal_clock, "parametric": parametric}
            for init in INITIALIZATIONS:
                path = root / "results/v2/pht/models" / f"clock_{seed}_{law}_{init}.npz"
                if not path.is_file():
                    raise FileNotFoundError(f"Preserved v2 checkpoint is required: {path}")
                clock = NeuralClock(init); clock.net = MLP.load(path)
                clocks[f"neural_{init}"] = clock
                provenance.append({"data_seed": seed, "law": law, "initialization_seed": init,
                    "checkpoint": str(path.relative_to(root)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "clock_training_reused": True, "clock_training_seconds_excluded_from_online_cost": True})
            for ci, condition in enumerate(CONDITIONS):
                obs_full, truth_full = generate_data(160, base + 10 + ci, law, condition)
                obs, truth = obs_full.subset(slice(0, n)), truth_full.rul[:n]
                pred, plugins, times = {}, {}, {}
                for name, clock in clocks.items():
                    before = perf_counter(); plugins[name] = physical_predict(obs, clock)["rul"]
                    times[name + "_ls"] = perf_counter() - before
                    before = perf_counter(); pred[name] = posterior_with_evidence(obs, clock, prior, order=128)
                    times[name + "_posterior"] = perf_counter() - before
                    # Accuracy budget is fixed: all units, all components, same
                    # quadrature target. Reference compute is never free online.
                    before = perf_counter(); reference = posterior_with_evidence(obs, clock, prior, order=256)
                    check_seconds = perf_counter() - before
                    dr = float(np.max(np.abs(pred[name]["rul"] - reference["rul"])))
                    dp = float(np.max(np.abs(pred[name]["failure_probability"] - reference["failure_probability"])))
                    dz = float(np.max(np.abs(pred[name]["log_evidence"] - reference["log_evidence"])))
                    audits.append({"data_seed": seed, "law": law, "condition": condition, "clock": name,
                        "max_rul_delta": dr, "max_probability_delta": dp, "max_log_evidence_delta": dz,
                        "mean_quadrature_nodes_per_unit": float(np.mean(pred[name]["node_count"])),
                        "max_quadrature_nodes_per_unit": int(np.max(pred[name]["node_count"])),
                        "reference_seconds": check_seconds})
                    if max(dr, dz) > 1e-6 or dp > 1e-8:
                        raise AssertionError(("PHT v3 quadrature accuracy failed", audits[-1]))
                failure_truth = truth[:, None] <= np.asarray(HORIZONS)
                for init in INITIALIZATIONS:
                    ordered = ["nominal", "parametric", f"neural_{init}"]
                    before = perf_counter()
                    fixed = mix_components([pred[key] for key in ordered], evidence_weighted=False)
                    fixed_extra = perf_counter() - before
                    before = perf_counter()
                    mixed = mix_components([pred[key] for key in ordered], evidence_weighted=True)
                    mix_extra = perf_counter() - before
                    methods = {}
                    for key in ordered:
                        label = key.split("_")[0]
                        methods[label + "_ls"] = (plugins[key], (plugins[key][:, None] <= np.asarray(HORIZONS)).astype(float), times[key + "_ls"], np.minimum(plugins[key], 100.))
                        methods[label + "_posterior"] = (pred[key]["rul"], pred[key]["failure_probability"], times[key + "_posterior"], pred[key]["capped_rul"])
                    component_cost = sum(times[key + "_posterior"] for key in ordered)
                    methods["fixed_clock_mixture"] = (fixed["rul"], fixed["failure_probability"], component_cost + fixed_extra, fixed["capped_rul"])
                    methods["evidence_clock_mixture"] = (mixed["rul"], mixed["failure_probability"], component_cost + mix_extra, mixed["capped_rul"])
                    prefix = f"s{seed}_{law}_{condition}_i{init}"
                    arrays[prefix + "_truth"] = truth
                    arrays[prefix + "_evidence_weights"] = mixed["weights"]
                    arrays[prefix + "_component_log_evidence"] = np.column_stack([pred[key]["log_evidence"] for key in ordered])
                    for method, (rul, probability, seconds, capped_rul) in methods.items():
                        rows.append({"data_seed": seed, "initialization_seed": init, "law": law,
                            "condition": condition, "method": method, "n_test": n,
                            "rmse": float(np.sqrt(np.mean((rul - truth) ** 2))),
                            "mae": float(np.mean(np.abs(rul - truth))),
                            "brier": float(np.mean((probability - failure_truth) ** 2)),
                            "capped_target_rmse": float(np.sqrt(np.mean((capped_rul - np.minimum(truth, 100.)) ** 2))),
                            "inference_seconds": seconds,
                            "evidence_nominal_weight": float(mixed["weights"][:, 0].mean()),
                            "evidence_parametric_weight": float(mixed["weights"][:, 1].mean()),
                            "evidence_neural_weight": float(mixed["weights"][:, 2].mean())})
                        arrays[prefix + "_" + method + "_rul"] = rul
                        arrays[prefix + "_" + method + "_probability"] = probability
                        arrays[prefix + "_" + method + "_capped_rul"] = capped_rul
                    bounds = paired_plan_bounds(obs, [clocks[key] for key in ordered], prior)
                    pw = bounds["paired_upper"] - bounds["paired_lower"]
                    iw = bounds["independent_upper"] - bounds["independent_lower"]
                    plan_rows.append({"data_seed": seed, "initialization_seed": init, "law": law,
                        "condition": condition, "n_test": n, "mean_paired_width": float(pw.mean()),
                        "mean_independent_width": float(iw.mean()),
                        "paired_wider_than_independent_count": int(np.sum(pw > iw + 1e-10)),
                        "positive_order_proved_in_declared_set": int(np.sum(bounds["paired_lower"] > 0)),
                        "set_scope": "shared finite clock library and broad nuisance support; model dependent"})
                    for key, value in bounds.items(): arrays[prefix + "_plan_" + key] = value
    alignment = alignment_experiment(output_dir, seeds)
    summary = {
        "config": {"data_seeds": list(seeds), "initialization_seeds": list(INITIALIZATIONS),
            "laws": list(LAWS), "conditions": list(CONDITIONS), "n_train": 320,
            "n_test_per_condition": n, "unique_posterior_test_units": len(seeds) * len(LAWS) * len(CONDITIONS) * n,
            "horizons": list(HORIZONS), "quadrature_orders": [128, 256], "rul_cap": 100.,
            "posterior_prior": "same nominal-clock training-moment truncated Gaussian for all clock hypotheses",
            "clock_model_prior": "equal weights for nominal, parametric, neural within each initialization",
            "parameter_support": {"d0": list(PHYSICAL_D), "rate": list(PHYSICAL_K)},
            "runtime_scope": "frozen checkpoint inference plus actual component and combination costs; validation quadrature separate",
            "no_same_history_prior_refit": True,
            "means_finite_only_under_declared_positive_rate_support": True},
        "posterior_comparison": _aggregate(rows, ["law", "condition", "method"],
            ["rmse", "mae", "brier", "capped_target_rmse", "inference_seconds"]),
        "raw_metrics": rows,
        "clock_weights": _aggregate([r for r in rows if r["method"] == "evidence_clock_mixture"],
            ["law", "condition"], ["evidence_nominal_weight", "evidence_parametric_weight", "evidence_neural_weight"]),
        "quadrature_audit": {"comparisons": len(audits),
            "max_rul_delta": max(r["max_rul_delta"] for r in audits),
            "max_probability_delta": max(r["max_probability_delta"] for r in audits),
            "max_log_evidence_delta": max(r["max_log_evidence_delta"] for r in audits),
            "total_reference_seconds": sum(r["reference_seconds"] for r in audits)},
        "paired_plan_comparison": _aggregate(plan_rows, ["law", "condition"], ["mean_paired_width", "mean_independent_width"]),
        "plan_contract_violations": sum(r["paired_wider_than_independent_count"] for r in plan_rows),
        "alignment": alignment, "identifiability_and_intervention": identifiability_diagnostics(),
        "checkpoint_provenance": provenance,
        "limitations": ["synthetic proxy, not original PHT/LSTM reproduction",
            "empirical-Bayes training prior and finite fitted clock library are not full parameter/function uncertainty",
            "evidence weights can be wrong under model misspecification or unobserved future-load shift",
            "three independent data seeds support exploratory description only",
            "plan model-set bounds are not causal or conformal counterfactual guarantees"],
        "total_seconds": perf_counter() - start}
    _csv(output_dir / "posterior_metrics.csv", rows)
    _csv(output_dir / "paired_plan_metrics.csv", plan_rows)
    _csv(output_dir / "quadrature_audit.csv", audits)
    (output_dir / "prior_parametric_training.json").write_text(json.dumps(training, indent=2))
    np.savez_compressed(output_dir / "predictions.npz", **arrays)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    return summary
