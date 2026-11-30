"""Observable-only PHT follow-up: profile clocks, population priors and bounds.

This is a synthetic cumulative-exposure model.  It does not reproduce the
published sensor-learned PHT/LSTM construction.  All fitted-clock APIs receive
Observations, which deliberately has no true clock, rate, initial damage or RUL.
The 2-D polygon bounds below are floating-point numerical enclosures, not a
directed-rounding certificate and not an enclosure of clock/model uncertainty.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss

from pht_abc_pinn.nn import MLP, Standardizer
from pht_abc_pinn.pht import physics_loss_grad, physics_readout


PHYSICAL_D = (0.0, 0.3)
PHYSICAL_K = (0.01, 0.09)
GENERATOR_D = (0.05, 0.20)
GENERATOR_K = (0.02, 0.06)
INITIALIZATION_SEEDS = (11, 29)
HORIZONS = (5.0, 10.0, 20.0)


@dataclass(frozen=True)
class Observations:
    times: np.ndarray
    loads: np.ndarray
    sensor: np.ndarray
    future_load: np.ndarray
    noise_sd: float

    def subset(self, ids):
        return Observations(self.times[ids], self.loads[ids], self.sensor[ids],
                            self.future_load[ids], self.noise_sd)

    def __len__(self):
        return len(self.sensor)


@dataclass(frozen=True)
class HiddenTruth:
    d0: np.ndarray
    rate: np.ndarray
    tau: np.ndarray
    rul: np.ndarray


def nominal_clock(load):
    return np.exp(0.7 * np.asarray(load, float))


def generator_clock(load, law="known_correct"):
    load = np.asarray(load, float)
    if law == "known_correct":
        return nominal_clock(load)
    if law == "nonlinear_clock":
        return np.exp(0.7 * load + 0.5 * load ** 2 + 0.25 * np.sin(3 * load))
    raise ValueError(law)


def exposure(obs: Observations, clock: Callable):
    speed = np.asarray(clock(obs.loads), float)
    if speed.shape != obs.loads.shape or not np.all(np.isfinite(speed)) or np.any(speed <= 0):
        raise ValueError("The physical clock must be positive and finite.")
    if np.any(np.diff(obs.times, axis=1) <= 0):
        raise ValueError("Observation times must increase strictly.")
    return np.column_stack((np.zeros(len(obs)), np.cumsum(np.diff(obs.times) * speed, axis=1)))


def generate_data(n, seed, law="known_correct", condition="id"):
    rng = np.random.default_rng(seed)
    times = np.linspace(0, 1, 8)[None, :] * rng.uniform(2.5, 3.5, (n, 1))
    shifted = "heldout" in condition
    loads = rng.uniform(0.75, 1.05, (n, 7)) if shifted else rng.uniform(-0.6, 0.6, (n, 7))
    future_shifted = shifted or condition.startswith("future_load_shift")
    future_load = rng.uniform(0.8, 1.1, n) if future_shifted else rng.uniform(-0.5, 0.5, n)
    noise_sd = 0.03 if "noisy" in condition else 0.01
    stub = Observations(times, loads, np.zeros_like(times), future_load, noise_sd)
    tau = exposure(stub, lambda l: generator_clock(l, law))
    d0 = rng.uniform(*GENERATOR_D, n)
    rate = rng.uniform(*GENERATOR_K, n)
    clean = d0[:, None] + rate[:, None] * tau
    sensor = clean + rng.normal(0, noise_sd, clean.shape)
    rul = ((1 - d0) / rate - tau[:, -1]) / generator_clock(future_load, law)
    if np.any(rul <= 0):
        raise AssertionError("The generator must leave every forecast-origin unit alive.")
    return Observations(times, loads, sensor, future_load, noise_sd), HiddenTruth(d0, rate, tau, rul)


def constrained_ls(tau, sensor, d_bounds=PHYSICAL_D, k_bounds=PHYSICAL_K):
    """Exact convex box-constrained two-parameter LS via all four active edges."""
    tau, sensor = np.atleast_2d(tau), np.atleast_2d(sensor)
    tmean, ymean = tau.mean(axis=1), sensor.mean(axis=1)
    centered = tau - tmean[:, None]
    denominator = np.sum(centered ** 2, axis=1)
    if np.any(denominator <= 1e-20):
        raise ValueError("A rate requires nonzero exposure span.")
    kfree = np.sum(centered * (sensor - ymean[:, None]), axis=1) / denominator
    dfree = ymean - kfree * tmean
    candidates_d, candidates_k = [], []
    candidates_d.append(np.clip(dfree, *d_bounds))
    candidates_k.append(np.clip(kfree, *k_bounds))
    for d in d_bounds:
        k = np.clip(np.sum(tau * (sensor - d), axis=1) / np.sum(tau * tau, axis=1), *k_bounds)
        candidates_d.append(np.full(len(tau), d))
        candidates_k.append(k)
    for k in k_bounds:
        candidates_d.append(np.clip(ymean - k * tmean, *d_bounds))
        candidates_k.append(np.full(len(tau), k))
    d, k = np.stack(candidates_d, axis=1), np.stack(candidates_k, axis=1)
    sse = np.sum((d[:, :, None] + k[:, :, None] * tau[:, None, :] - sensor[:, None, :]) ** 2, axis=2)
    best = np.argmin(sse, axis=1)
    return d[np.arange(len(tau)), best], k[np.arange(len(tau)), best]


def physical_predict(obs: Observations, clock: Callable):
    tau = exposure(obs, clock)
    d, k = constrained_ls(tau, obs.sensor)
    speed = clock(obs.future_load)
    rul = np.maximum(0.0, ((1 - d) / k - tau[:, -1]) / speed)
    return {"rul": rul, "d0": d, "rate": k, "tau": tau,
            "sensor_mse": np.mean((d[:, None] + k[:, None] * tau - obs.sensor) ** 2, axis=1)}


class NeuralClock:
    """a(l)=exp(0.7*l+1.5*tanh((g(l)-g(0))/1.5)); a(0)=1 exactly."""
    def __init__(self, seed=11):
        self.net = MLP(1, (8,), 1, seed)
        self.net.parameters[-2][...] = 0
        self.net.parameters[-1][...] = 0

    def __call__(self, load):
        load = np.asarray(load, float)
        raw = self.net.predict(load.reshape(-1, 1))[:, 0]
        anchor = self.net.predict(np.zeros((1, 1)))[0, 0]
        correction = 1.5 * np.tanh((raw - anchor) / 1.5)
        return np.exp(0.7 * load + correction.reshape(load.shape))

    def objective_gradient(self, obs: Observations, regularization=0.003):
        flat = obs.loads.reshape(-1)
        x = np.concatenate((flat, [0.0]))[:, None]
        raw = self.net.forward(x)[:, 0]
        z = (raw[:-1] - raw[-1]) / 1.5
        delta = 1.5 * np.tanh(z)
        speed = np.exp(0.7 * flat + delta).reshape(obs.loads.shape)
        dt = np.diff(obs.times, axis=1)
        tau = np.column_stack((np.zeros(len(obs)), np.cumsum(dt * speed, axis=1)))
        d, k = constrained_ls(tau, obs.sensor)
        residual = d[:, None] + k[:, None] * tau - obs.sensor
        loss = np.mean(residual ** 2) / obs.noise_sd ** 2 + regularization * np.mean(delta ** 2)
        g_tau = 2 * residual * k[:, None] / (residual.size * obs.noise_sd ** 2)
        g_exposure = np.cumsum(g_tau[:, 1:][:, ::-1], axis=1)[:, ::-1]
        g_delta = (g_exposure * dt * speed).reshape(-1) + 2 * regularization * delta / len(delta)
        g_raw = g_delta * (1 - np.tanh(z) ** 2)
        gradient = np.concatenate((g_raw, [-g_raw.sum()]))[:, None]
        self.net.backward(gradient)
        return float(loss)


def fit_neural_clock(train: Observations, validation: Observations, seed=11, steps=700):
    model = NeuralClock(seed)
    best, best_state, selected_step = math.inf, model.net.get_state(), 0
    history = []
    start = time.perf_counter()
    for step in range(steps):
        objective = model.objective_gradient(train)
        model.net.step(lr=0.01, clip_norm=10)
        if (step + 1) % 25 == 0 or step == 0:
            score = float(np.mean(physical_predict(validation, model)["sensor_mse"]) / validation.noise_sd ** 2)
            history.append({"step": step + 1, "train_profile_objective": objective,
                            "validation_profile_sensor_objective": score})
            if score < best:
                best, best_state, selected_step = score, model.net.get_state(), step + 1
    model.net.set_state(best_state)
    return model, {"initialization_seed": seed, "selected_step": selected_step,
                   "validation_profile_sensor_objective": best,
                   "training_seconds": time.perf_counter() - start,
                   "parameter_count": model.net.parameter_count, "history": history}


def fit_parametric_clock(train: Observations):
    def objective(gamma):
        return float(np.mean(physical_predict(train, lambda l: np.exp(gamma * l))["sensor_mse"]))
    start = time.perf_counter()
    result = minimize_scalar(objective, bounds=(-0.2, 2.0), method="bounded",
                             options={"xatol": 1e-8})
    gamma = float(result.x)
    return lambda load: np.exp(gamma * np.asarray(load)), {"gamma": gamma,
        "training_sensor_mse": float(result.fun), "training_seconds": time.perf_counter() - start}


def _features(obs, clock):
    return np.column_stack((obs.sensor, exposure(obs, clock), obs.loads, obs.future_load))


def fit_readout(train, train_rul, validation, validation_rul, init_seed, observation_weight, steps=1000):
    """The only learner allowed to receive supervised RUL labels in this module."""
    scaler = Standardizer.fit(_features(train, nominal_clock))
    x, xv = scaler.transform(_features(train, nominal_clock)), scaler.transform(_features(validation, nominal_clock))
    tau = exposure(train, nominal_clock)
    speed = nominal_clock(train.future_load)
    val_tau = exposure(validation, nominal_clock)
    yscale = float(np.std(train_rul))
    model = MLP(x.shape[1], (32, 32), 2, init_seed)
    rng = np.random.default_rng(init_seed + 5000)
    best, selected, state = math.inf, 0, model.get_state()
    history = []
    start = time.perf_counter()
    for step in range(steps):
        ids = rng.integers(0, len(train), 64)
        loss = model.train_batch(x[ids], lambda out: physics_loss_grad(
            out, tau[ids], train.sensor[ids], speed[ids], train_rul[ids], yscale, observation_weight), lr=0.003)
        if (step + 1) % 50 == 0 or step == 0:
            pred = physics_readout(model.predict(xv), val_tau[:, -1], nominal_clock(validation.future_load))[0]
            score = float(np.sqrt(np.mean((np.maximum(0, pred) - validation_rul) ** 2)))
            history.append({"step": step + 1, "training_objective": loss, "validation_rul_rmse": score})
            if score < best:
                best, selected, state = score, step + 1, model.get_state()
    model.set_state(state)
    return model, scaler, {"observation_weight": observation_weight, "initialization_seed": init_seed,
        "selected_step": selected, "validation_rul_rmse": best,
        "training_seconds": time.perf_counter() - start, "history": history}


@dataclass(frozen=True)
class PopulationPrior:
    name: str
    d_bounds: tuple[float, float]
    k_bounds: tuple[float, float]
    d_mean: float | None = None
    d_sd: float | None = None
    k_mean: float | None = None
    k_sd: float | None = None


def estimate_training_prior(train: Observations, clock: Callable):
    """Independent training population only; no current-unit empirical Bayes."""
    tau = exposure(train, clock)
    d, k = constrained_ls(tau, train.sensor)
    nobs = tau.shape[1]
    sxx = np.sum((tau - tau.mean(axis=1, keepdims=True)) ** 2, axis=1)
    noise_var_k = train.noise_sd ** 2 / sxx
    noise_var_d = train.noise_sd ** 2 * (1 / nobs + tau.mean(axis=1) ** 2 / sxx)
    var_d = max(float(np.var(d, ddof=1) - np.mean(noise_var_d)), 0.005 ** 2)
    var_k = max(float(np.var(k, ddof=1) - np.mean(noise_var_k)), 0.002 ** 2)
    return PopulationPrior("training_moment_gaussian", PHYSICAL_D, PHYSICAL_K,
                           float(np.mean(d)), math.sqrt(var_d), float(np.mean(k)), math.sqrt(var_k))


def generator_prior():
    return PopulationPrior("true_generator_uniform_oracle", GENERATOR_D, GENERATOR_K)


def _normal_interval_mass(lower, upper):
    lower, upper = np.asarray(lower), np.asarray(upper)
    mass = np.where(lower > 0, ndtr(-lower) - ndtr(-upper), ndtr(upper) - ndtr(lower))
    return np.maximum(0.0, mass)


@lru_cache(maxsize=16)
def _quadrature_rule(points):
    return leggauss(points)


def _event_aligned_k_rule(k_bounds, marginal_mean, marginal_sd, conditional_intercept,
                         conditional_slope, conditional_sd, d_bounds, tau_current,
                         future_speed, horizons, nominal_order, boundary_gaussians=()):
    """Split at known Gaussian transition scales and physical event/support cuts.

    This depends only on observations, declared priors and the fixed clock.
    It is numerical integration, not decision-policy tuning or a true-RUL input.
    """
    lo, hi = k_bounds
    points = [lo, hi]
    offsets = (-12.0, -6.0, -3.0, -1.0, 0.0, 1.0, 3.0, 6.0, 12.0)
    for center, width in [(marginal_mean, marginal_sd), *boundary_gaussians]:
        points.extend(center + z * width for z in offsets)
        # A Gaussian mode beyond a physical bound produces a thinner truncated
        # tail layer than its ordinary SD, particularly under clock misspecification.
        for bound, direction in ((lo, 1), (hi, -1)):
            tail_width = width ** 2 / max(abs(center - bound), width)
            points.extend(bound + direction * z * tail_width for z in (.25, 1., 3., 6., 12., 24.))
    if abs(conditional_slope) > 1e-15:
        for d in d_bounds:
            center = (conditional_intercept - d) / conditional_slope
            width = conditional_sd / abs(conditional_slope)
            points.extend(center + z * width for z in offsets)
    for total in [tau_current, *[tau_current + future_speed * h for h in horizons]]:
        if total > 0:
            points.extend((1 - d) / total for d in d_bounds)
        denominator = total - conditional_slope
        if abs(denominator) > 1e-15:
            center = (1 - conditional_intercept) / denominator
            width = conditional_sd / abs(denominator)
            points.extend(center + z * width for z in offsets)
    edges = np.array(sorted({float(p) for p in points if lo <= p <= hi}))
    # Avoid machine-identical sliver segments without removing narrow CDF layers.
    edges = edges[np.r_[True, np.diff(edges) > 1e-15 * max(1.0, hi - lo)]]
    per_segment = max(8, int(math.ceil(nominal_order / 8)))
    nodes, weights = _quadrature_rule(per_segment)
    halfwidth = np.diff(edges) / 2
    midpoint = (edges[:-1] + edges[1:]) / 2
    k = (midpoint[:, None] + halfwidth[:, None] * nodes).reshape(-1)
    w = (halfwidth[:, None] * weights).reshape(-1)
    return k, w, per_segment


def posterior_predict(obs: Observations, clock: Callable, prior: PopulationPrior,
                      horizons=HORIZONS, order=128):
    """2-D posterior, analytic d0 integral and event-aligned Gauss-Legendre in k.

    Alive-at-origin is an observed condition: truncate d0+k*tau_current < 1.
    Returns E[RUL|history, alive, fixed clock], not RUL(E[d0],E[k]).
    ``order`` is a nominal accuracy budget: use ceil(order/8) nodes per segment.
    The actual per-unit node count is returned, so adaptive work is not hidden.
    """
    if order < 1 or any(h < 0 for h in horizons):
        raise ValueError("Positive quadrature order and nonnegative horizons are required.")
    tau = exposure(obs, clock)
    speed = clock(obs.future_load)
    sigma2 = obs.noise_sd ** 2
    nobs = obs.sensor.shape[1]
    prior_d_precision = 0.0 if prior.d_sd is None else 1 / prior.d_sd ** 2
    prior_k_precision = 0.0 if prior.k_sd is None else 1 / prior.k_sd ** 2
    precision_d = nobs / sigma2 + prior_d_precision
    conditional_sd = 1 / math.sqrt(precision_d)
    d_prior_numerator = 0.0 if prior.d_mean is None else prior.d_mean * prior_d_precision
    k_prior_numerator = 0.0 if prior.k_mean is None else prior.k_mean * prior_k_precision
    predictions, probabilities, d_means, k_means, counts = [], [], [], [], []
    for i in range(len(obs)):
        cross_precision = float(tau[i].sum() / sigma2)
        numerator_d = float(obs.sensor[i].sum() / sigma2 + d_prior_numerator)
        conditional_intercept = numerator_d / precision_d
        conditional_slope = cross_precision / precision_d
        precision_k = float(np.dot(tau[i], tau[i]) / sigma2 + prior_k_precision)
        numerator_k = float(np.dot(tau[i], obs.sensor[i]) / sigma2 + k_prior_numerator)
        marginal_precision = precision_k - cross_precision ** 2 / precision_d
        if marginal_precision <= 0:
            raise ValueError("A posterior rate requires identifiable exposure variation.")
        marginal_numerator = numerator_k - cross_precision * numerator_d / precision_d
        marginal_mean = marginal_numerator / marginal_precision
        marginal_sd = 1 / math.sqrt(marginal_precision)
        boundary_gaussians = [((numerator_k - cross_precision * d) / precision_k,
                               1 / math.sqrt(precision_k)) for d in prior.d_bounds]
        alive_precision = precision_k - 2 * tau[i, -1] * cross_precision + tau[i, -1] ** 2 * precision_d
        if alive_precision > 0:
            alive_numerator = tau[i, -1] * (precision_d - numerator_d) + numerator_k - cross_precision
            boundary_gaussians.append((alive_numerator / alive_precision, 1 / math.sqrt(alive_precision)))
        k, weights, points_per_segment = _event_aligned_k_rule(
            prior.k_bounds, marginal_mean, marginal_sd, conditional_intercept,
            conditional_slope, conditional_sd, prior.d_bounds, tau[i, -1], speed[i], horizons, order,
            boundary_gaussians)
        mean_d = conditional_intercept - conditional_slope * k
        upper = np.minimum(prior.d_bounds[1], 1 - k * tau[i, -1])
        a = (prior.d_bounds[0] - mean_d) / conditional_sd
        b = (upper - mean_d) / conditional_sd
        alive = upper > prior.d_bounds[0]
        mass_d = np.where(alive, _normal_interval_mass(a, b), 0.0)
        peak = float(np.clip(marginal_mean, *prior.k_bounds))
        log_kernel = -0.5 * ((k - marginal_mean) ** 2 - (peak - marginal_mean) ** 2) / marginal_sd ** 2
        kernel_weights = np.exp(log_kernel) * weights
        normalization = float(np.dot(kernel_weights, mass_d))
        if normalization <= 0 or not math.isfinite(normalization):
            raise FloatingPointError("Posterior normalization failed.")
        d_first_moment = mean_d * mass_d + conditional_sd / math.sqrt(2 * math.pi) * (
            np.exp(-0.5 * a * a) - np.exp(-0.5 * b * b))
        d_first_moment = np.where(alive, d_first_moment, 0.0)
        rul_moment = ((mass_d - d_first_moment) / k - tau[i, -1] * mass_d) / speed[i]
        predictions.append(float(np.dot(kernel_weights, rul_moment) / normalization))
        d_means.append(float(np.dot(kernel_weights, d_first_moment) / normalization))
        k_means.append(float(np.dot(kernel_weights, mass_d * k) / normalization))
        failure = []
        for horizon in horizons:
            cutoff = np.maximum(1 - k * (tau[i, -1] + speed[i] * horizon), prior.d_bounds[0])
            failure_mass = np.where(alive, _normal_interval_mass((cutoff - mean_d) / conditional_sd, b), 0.0)
            failure.append(float(np.clip(np.dot(kernel_weights, failure_mass) / normalization, 0, 1)))
        probabilities.append(failure)
        counts.append(len(k))
    return {"rul": np.asarray(predictions), "failure_probability": np.asarray(probabilities),
            "d0_mean": np.asarray(d_means), "rate_mean": np.asarray(k_means), "order": order,
            "points_per_segment": points_per_segment, "quadrature_points_per_unit": np.asarray(counts)}


def finite_bin_identifiability(seed=0):
    """Rank and constructive gauge demonstration for the declared finite model."""
    rng = np.random.default_rng(seed)
    true_a = np.array([1.0, 1.6, 2.2, 3.0])
    true_k = np.array([0.025, 0.035, 0.045, 0.055])
    graphs = {
        "connected": [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2), (2, 3), (3, 3), (3, 0)],
        "disconnected": [(0, 0), (0, 1), (1, 0), (1, 1), (2, 2), (2, 3), (3, 2), (3, 3)],
    }
    answer = {}
    for name, edges in graphs.items():
        design = np.zeros((len(edges), 7))
        lograte = []
        for row, (unit, load_bin) in enumerate(edges):
            design[row, unit] = 1
            if load_bin:
                design[row, 4 + load_bin - 1] = 1
            lograte.append(math.log(true_k[unit] * true_a[load_bin]))
        fitted = np.linalg.lstsq(design, lograte, rcond=None)[0]
        noise_rows = []
        for noise in (0.0, 0.02, 0.1):
            errors, heldout_errors = [], []
            for _ in range(100):
                estimate = np.linalg.lstsq(design, np.asarray(lograte) + rng.normal(0, noise, len(edges)), rcond=None)[0]
                errors.append(float(np.sqrt(np.mean((design @ estimate - np.asarray(lograte)) ** 2))))
                heldout_errors.append(float((math.exp(estimate[2]) / true_k[2] - 1) ** 2))
            noise_rows.append({"log_rate_noise_sd": noise, "training_lograte_rmse_mean": float(np.mean(errors)),
                               "heldout_unit2_reference_load_relative_rmse": float(np.sqrt(np.mean(heldout_errors)))})
        answer[name] = {"edges": edges, "anchored_parameter_count": 7,
            "matrix_rank": int(np.linalg.matrix_rank(design)),
            "singular_values": np.linalg.svd(design, compute_uv=False).tolist(),
            "observed_lograte_max_error": float(np.max(np.abs(design @ fitted - lograte))),
            "noise": noise_rows}
    changed_k, changed_a = true_k.copy(), true_a.copy()
    changed_k[2:] *= 1.8
    changed_a[2:] /= 1.8
    identical = [abs(true_k[i] * true_a[r] - changed_k[i] * changed_a[r])
                 for i, r in graphs["disconnected"]]
    answer["disconnected_gauge_counterexample"] = {
        "unanchored_component_scale": 1.8, "max_observed_rate_difference": max(identical),
        "reference_load_future_rate_original": float(true_k[2]),
        "reference_load_future_rate_alternative": float(changed_k[2]),
        "future_rul_at_current_damage_0p4_original": float(0.6 / true_k[2]),
        "future_rul_at_current_damage_0p4_alternative": float(0.6 / changed_k[2])}
    answer["scope"] = "Finite multiplicative bin model; graph connectivity does not identify an unobserved continuous neural-clock function."
    return answer


def _clip_polygon(poly, total_exposure, fail):
    if not len(poly):
        return np.empty((0, 2))
    result = []
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        fa = a[0] + total_exposure * a[1] - 1
        fb = b[0] + total_exposure * b[1] - 1
        ina, inb = (fa >= 0, fb >= 0) if fail else (fa <= 0, fb <= 0)
        if ina:
            result.append(a)
        if ina != inb:
            result.append(a + (b - a) * (-fa / (fb - fa)))
    return np.asarray(result).reshape(-1, 2)


def _area(poly):
    if len(poly) < 3:
        return 0.0
    return abs(float(np.dot(poly[:, 0], np.roll(poly[:, 1], 1)) -
                     np.dot(poly[:, 1], np.roll(poly[:, 0], 1)))) / 2


def _quadratic_range(poly, design, observed):
    if len(poly) == 0 or _area(poly) < 1e-22:
        return None
    q = design.T @ design
    c = design.T @ observed
    center = np.linalg.solve(q, c)
    candidates = list(poly)
    sign = []
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        edge = b - a
        denominator = float(edge @ q @ edge)
        if denominator > 1e-30:
            t = float(np.clip(edge @ (c - q @ a) / denominator, 0, 1))
            candidates.append(a + t * edge)
        sign.append(float(edge[0] * (center[1] - a[1]) - edge[1] * (center[0] - a[0])))
    if min(sign) >= -1e-13 or max(sign) <= 1e-13:
        candidates.append(center)
    values = np.sum((np.asarray(candidates) @ design.T - observed) ** 2, axis=1)
    vertices = np.sum((poly @ design.T - observed) ** 2, axis=1)
    return float(np.min(values)), float(np.max(vertices))


def _fractional_upper(cells, complement=False):
    """Each entry has mass and feasible (event indicator, Llo, Lhi) alternatives."""
    masses = np.asarray([mass for mass, _ in cells])
    alternatives = np.asarray([choices if len(choices) == 2 else choices + choices for _, choices in cells])
    events, likelihood_low, likelihood_high = alternatives[:, :, 0], alternatives[:, :, 1], alternatives[:, :, 2]
    if complement:
        events = 1 - events
    lo, hi = 0.0, 1.0
    for _ in range(42):
        mid = (lo + hi) / 2
        coefficient = events - mid
        candidates = coefficient * np.where(coefficient >= 0, likelihood_high, likelihood_low)
        support = float(np.sum(masses * np.max(candidates, axis=1)))
        if support > 0:
            lo = mid
        else:
            hi = mid
    return hi


class PolygonBoundEvaluator:
    """A fixed observed case with cached extrema for unchanged refinement cells."""
    def __init__(self, obs: Observations, clock: Callable, horizon: float):
        if len(obs) != 1:
            raise ValueError("A bound case contains one observed unit.")
        tau = exposure(obs, clock)[0]
        self.total = float(tau[-1] + clock(obs.future_load)[0] * horizon)
        if GENERATOR_D[1] + GENERATOR_K[1] * tau[-1] >= 1:
            raise ValueError("This uniform-prior bound implementation requires its entire support alive.")
        self.design = np.column_stack((np.ones_like(tau), tau))
        self.y = obs.sensor[0].copy()
        global_poly = np.array([[GENERATOR_D[0], GENERATOR_K[0]], [GENERATOR_D[1], GENERATOR_K[0]],
                                [GENERATOR_D[1], GENERATOR_K[1]], [GENERATOR_D[0], GENERATOR_K[1]]])
        self.baseline = _quadratic_range(global_poly, self.design, self.y)[0]
        self.total_area = (GENERATOR_D[1] - GENERATOR_D[0]) * (GENERATOR_K[1] - GENERATOR_K[0])
        self.noise_sd = obs.noise_sd
        self.cache = {}

    def _likelihood_range(self, poly):
        low, high = _quadratic_range(poly, self.design, self.y)
        # Small outward slack reduces float cancellation; it is not an interval proof.
        return (math.exp(max(-745.0, -(high - self.baseline + 1e-13) / (2 * self.noise_sd ** 2))),
                math.exp(min(0.0, -(low - self.baseline - 1e-13) / (2 * self.noise_sd ** 2))))

    def __call__(self, rectangles, method="event_aligned_box"):
        if method not in ("axis_box", "joint", "event_aligned_box"):
            raise ValueError(method)
        cells, priorities = [], []
        evaluations = 0
        for rectangle in rectangles:
            key = tuple(rectangle)
            if key not in self.cache:
                d1, d2, k1, k2 = key
                poly = np.array([[d1, k1], [d2, k1], [d2, k2], [d1, k2]])
                mass = (d2 - d1) * (k2 - k1) / self.total_area
                llo, lhi = self._likelihood_range(poly)
                evaluations += 1
                states = []
                for state in (0, 1):
                    subpoly = _clip_polygon(poly, self.total, bool(state))
                    area = _area(subpoly)
                    if area < 1e-22:
                        continue
                    sublo, subhi = self._likelihood_range(subpoly)
                    states.append((state, sublo, subhi, area / self.total_area))
                    evaluations += 1
                self.cache[key] = (mass, llo, lhi, states)
            mass, llo, lhi, states = self.cache[key]
            if method == "axis_box":
                cells.append((mass, [(state, llo, lhi) for state, _, _, _ in states]))
            elif method == "joint":
                cells.append((mass, [(state, low, high) for state, low, high, _ in states]))
            else:
                cells.extend((area, [(state, low, high)]) for state, low, high, area in states)
            priorities.append(mass * (lhi - llo + (lhi if len(states) == 2 else 0)))
        upper = min(1.0, _fractional_upper(cells) + 1e-12)
        lower = max(0.0, 1 - _fractional_upper(cells, complement=True) - 1e-12)
        return {"lower": lower, "upper": upper, "priorities": priorities,
                "polygon_evaluations": evaluations, "effective_cells": len(cells)}


def posterior_polygon_bounds(obs: Observations, clock: Callable, horizon: float, rectangles, method="event_aligned_box"):
    """Fixed-clock numerical bounds; event alignment uses exact uniform subcell areas."""
    return PolygonBoundEvaluator(obs, clock, horizon)(rectangles, method)


def refinement_trace(obs, clock, case_id, horizon=10.0, thresholds=(0.2, 0.5, 0.8), max_cells=96):
    """Run actual adaptive actions; all timing is measured, not a fitted cost proxy."""
    reference_start = time.perf_counter()
    reference_128 = float(posterior_predict(obs, clock, generator_prior(), (horizon,), 128)["failure_probability"][0, 0])
    reference_256 = float(posterior_predict(obs, clock, generator_prior(), (horizon,), 256)["failure_probability"][0, 0])
    reference_seconds = time.perf_counter() - reference_start
    all_rows = []
    for method in ("axis_box", "joint", "event_aligned_box"):
        rectangles = [(GENERATOR_D[0], GENERATOR_D[1], GENERATOR_K[0], GENERATOR_K[1])]
        start, previous, cumulative_evaluations = time.perf_counter(), 0.0, 0
        evaluator = PolygonBoundEvaluator(obs, clock, horizon)
        step = 0
        while True:
            bounds = evaluator(rectangles, method)
            cumulative_evaluations += bounds["polygon_evaluations"]
            now = time.perf_counter() - start
            for threshold in thresholds:
                resolved = bounds["upper"] < threshold or bounds["lower"] > threshold
                all_rows.append({"case_id": case_id, "method": method, "step": step,
                    "cells": len(rectangles), "effective_cells": bounds["effective_cells"],
                    "lower": bounds["lower"], "upper": bounds["upper"],
                    "reference_probability": reference_256, "reference_order": 256,
                    "reference_probability_order128": reference_128,
                    "reference_quadrature_delta": abs(reference_128 - reference_256),
                    "reference_seconds": reference_seconds, "horizon": horizon,
                    "decision_threshold": threshold, "resolved": bool(resolved),
                    "decision": "operate" if bounds["upper"] < threshold else ("replace" if bounds["lower"] > threshold else "unresolved"),
                    "reference_decision": "operate" if reference_256 < threshold else "replace",
                    "decision_margin": min(abs(bounds["upper"] - threshold), abs(bounds["lower"] - threshold)),
                    "cumulative_seconds": now, "incremental_seconds": now - previous,
                    "cumulative_polygon_evaluations": cumulative_evaluations,
                    "contains_reference": bool(bounds["lower"] - 2e-8 <= reference_256 <= bounds["upper"] + 2e-8)})
            previous = now
            if len(rectangles) >= max_cells:
                break
            index = int(np.argmax(bounds["priorities"]))
            d1, d2, k1, k2 = rectangles.pop(index)
            if (d2 - d1) / 0.15 >= (k2 - k1) / 0.04:
                midpoint = (d1 + d2) / 2
                rectangles.extend([(d1, midpoint, k1, k2), (midpoint, d2, k1, k2)])
            else:
                midpoint = (k1 + k2) / 2
                rectangles.extend([(d1, d2, k1, midpoint), (d1, d2, midpoint, k2)])
            step += 1
    return all_rows


def _metrics(truth, predicted):
    err = predicted - truth
    return {"rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err))),
            "bias": float(np.mean(err)), "q95_absolute_error": float(np.quantile(np.abs(err), 0.95)),
            "normalized_rmse": float(np.sqrt(np.mean(err ** 2)) / np.mean(truth))}


def _csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _aggregate(rows, group_keys, metrics):
    grouped = {}
    for row in rows:
        key = tuple(row[k] for k in group_keys)
        grouped.setdefault(key, []).append(row)
    output = []
    for key, values in sorted(grouped.items()):
        record = dict(zip(group_keys, key))
        record["replicates"] = len(values)
        for metric in metrics:
            numbers = np.array([v[metric] for v in values])
            record[metric + "_mean"] = float(np.mean(numbers))
            record[metric + "_sd"] = float(np.std(numbers, ddof=1)) if len(numbers) > 1 else 0.0
        output.append(record)
    return output


def _aggregate_independent_data(rows, group_keys, metrics):
    """Average initialization variation within each data seed before replicate SD."""
    seed_rows = _aggregate(rows, ["data_seed", *group_keys], metrics)
    collapsed = [{**{key: row[key] for key in ["data_seed", *group_keys]},
                  **{metric: row[metric + "_mean"] for metric in metrics}}
                 for row in seed_rows]
    return _aggregate(collapsed, group_keys, metrics)


def run_experiment(output_dir: Path, seeds: list[int]):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "models").mkdir(exist_ok=True)
    if len(set(seeds)) < 3:
        raise ValueError("At least three independent data seeds are required.")
    start = time.perf_counter()
    clock_rows, readout_rows, posterior_rows, diagnostics, training = [], [], [], [], []
    saved_predictions = {}
    trace_rows = []
    conditions = ("id", "noisy", "heldout_load", "heldout_noisy", "future_load_shift")
    posterior_n = 80
    for data_seed in seeds:
        for law_index, law in enumerate(("known_correct", "nonlinear_clock")):
            base = int(data_seed) * 1000 + law_index * 100
            train, train_truth = generate_data(320, base + 1, law)
            validation, validation_truth = generate_data(120, base + 2, law)
            tests = {condition: generate_data(160, base + 10 + index, law, condition)
                     for index, condition in enumerate(conditions)}
            parametric, parametric_info = fit_parametric_clock(train)
            training.append({"data_seed": data_seed, "law": law, "model": "parametric_clock", **parametric_info})
            neural = {}
            for init in INITIALIZATION_SEEDS:
                model, info = fit_neural_clock(train, validation, init)
                model.net.save(output_dir / "models" / f"clock_{data_seed}_{law}_{init}.npz")
                neural[init] = model
                training.append({"data_seed": data_seed, "law": law, "model": "neural_clock", **info})
            clocks = {"nominal_clock_ls": (nominal_clock, -1), "parametric_clock_ls": (parametric, -1),
                      "true_clock_ls_oracle": (lambda load, law=law: generator_clock(load, law), -1),
                      **{f"neural_clock_ls_init{init}": (model, init) for init, model in neural.items()}}
            for condition, (obs, truth) in tests.items():
                prefix = f"s{data_seed}_{law}_{condition}"
                saved_predictions[prefix + "_truth_rul"] = truth.rul
                grid = np.linspace(0.75, 1.1, 101) if ("heldout" in condition or condition.startswith("future_load_shift")) else np.linspace(-0.6, 0.6, 101)
                for name, (clock, init) in clocks.items():
                    prediction = physical_predict(obs, clock)
                    row = {"data_seed": data_seed, "law": law, "condition": condition,
                           "model": name.split("_init")[0], "initialization_seed": init,
                           **_metrics(truth.rul, prediction["rul"]),
                           "clock_relative_rmse": float(np.sqrt(np.mean(((clock(grid) - generator_clock(grid, law)) / generator_clock(grid, law)) ** 2))),
                           "rate_rmse": float(np.sqrt(np.mean((prediction["rate"] - truth.rate) ** 2))),
                           "sensor_reconstruction_mse": float(np.mean(prediction["sensor_mse"]))}
                    clock_rows.append(row)
                    saved_predictions[prefix + "_" + name] = prediction["rul"]
                diagnostics.append({"data_seed": data_seed, "law": law, "condition": condition,
                    "rul_mean": float(np.mean(truth.rul)), "rul_sd": float(np.std(truth.rul)),
                    "true_exposure_information_mean": float(np.mean(np.sum((truth.tau - truth.tau.mean(axis=1, keepdims=True)) ** 2, axis=1))),
                    "noise_sd": obs.noise_sd, "n_test": len(obs)})
            # Identical architecture, initialization and minibatches; only one coefficient differs.
            if law == "known_correct":
                for init in INITIALIZATION_SEEDS:
                    for weight in (0.0, 2.0):
                        model, scaler, info = fit_readout(train, train_truth.rul, validation, validation_truth.rul, init, weight)
                        training.append({"data_seed": data_seed, "law": law, "model": "physical_readout", **info})
                        model.save(output_dir / "models" / f"readout_{data_seed}_{init}_weight{int(weight)}.npz")
                        np.savez_compressed(output_dir / "models" / f"readout_scaler_{data_seed}_{init}_weight{int(weight)}.npz", mean=scaler.mean, scale=scaler.scale)
                        for condition, (obs, truth) in tests.items():
                            tau = exposure(obs, nominal_clock)
                            rul, d, k, _ = physics_readout(model.predict(scaler.transform(_features(obs, nominal_clock))), tau[:, -1], nominal_clock(obs.future_load))
                            rul = np.maximum(0, rul)
                            row = {"data_seed": data_seed, "initialization_seed": init,
                                   "condition": condition, "observation_weight": weight,
                                   **_metrics(truth.rul, rul),
                                   "sensor_reconstruction_mse": float(np.mean((d[:, None] + k[:, None] * tau - obs.sensor) ** 2))}
                            readout_rows.append(row)
                            saved_predictions[f"s{data_seed}_{law}_{condition}_readout_{init}_w{int(weight)}"] = rul
            # Posterior budget fixed in advance: first 80 test units and init 11.
            for clock_name, clock in (("nominal_clock", nominal_clock), ("neural_clock_init11", neural[11]),
                                      ("true_clock_oracle", lambda l, law=law: generator_clock(l, law))):
                estimated = estimate_training_prior(train, clock)
                training.append({"data_seed": data_seed, "law": law, "model": "population_prior", "clock": clock_name,
                                 "prior": estimated.__dict__})
                for condition, (all_obs, all_truth) in tests.items():
                    obs = all_obs.subset(slice(0, posterior_n))
                    truth_rul = all_truth.rul[:posterior_n]
                    plugin = physical_predict(obs, clock)["rul"]
                    plugin_probability = (plugin[:, None] <= np.array(HORIZONS)).astype(float)
                    failure_truth = truth_rul[:, None] <= np.array(HORIZONS)
                    for prior in (estimated, generator_prior()):
                        t0 = time.perf_counter()
                        posterior = posterior_predict(obs, clock, prior, order=128)
                        reference = posterior_predict(obs, clock, prior, order=256)
                        rul_quadrature_delta = float(np.max(np.abs(posterior["rul"] - reference["rul"])))
                        probability_quadrature_delta = float(np.max(np.abs(posterior["failure_probability"] - reference["failure_probability"])))
                        if rul_quadrature_delta > 1e-7 or probability_quadrature_delta > 1e-8:
                            raise AssertionError(("Unconverged posterior quadrature", data_seed, law,
                                                  condition, clock_name, prior.name,
                                                  rul_quadrature_delta, probability_quadrature_delta))
                        row = {"data_seed": data_seed, "law": law, "condition": condition,
                            "clock": clock_name, "prior": prior.name, "n_test": posterior_n,
                            **_metrics(truth_rul, posterior["rul"]),
                            "plugin_rmse": _metrics(truth_rul, plugin)["rmse"],
                            "mse_difference_vs_plugin": float(np.mean((posterior["rul"] - truth_rul) ** 2 - (plugin - truth_rul) ** 2)),
                            "brier_mean": float(np.mean((posterior["failure_probability"] - failure_truth) ** 2)),
                            "plugin_brier_mean": float(np.mean((plugin_probability - failure_truth) ** 2)),
                            "probability_calibration_bias": float(np.mean(posterior["failure_probability"] - failure_truth)),
                            "max_rul_quadrature_delta": rul_quadrature_delta,
                            "max_probability_quadrature_delta": probability_quadrature_delta,
                            "quadrature_points_per_segment": posterior["points_per_segment"],
                            "mean_quadrature_points_per_unit": float(np.mean(posterior["quadrature_points_per_unit"])),
                            "max_quadrature_points_per_unit": int(np.max(posterior["quadrature_points_per_unit"])),
                            "quadrature_comparison_seconds": time.perf_counter() - t0}
                        posterior_rows.append(row)
                        key = f"s{data_seed}_{law}_{condition}_{clock_name}_{prior.name}"
                        saved_predictions[key + "_posterior_rul"] = posterior["rul"]
                        saved_predictions[key + "_posterior_probability"] = posterior["failure_probability"]
            # One observable-selected central-risk case per law/data seed; true parameters are never read.
            candidate_obs = tests["id"][0].subset(slice(0, posterior_n))
            probabilities = posterior_predict(candidate_obs, neural[11], generator_prior(), (20.0,), 128)["failure_probability"][:, 0]
            unit = int(np.argmin(np.abs(probabilities - 0.5)))
            selected_obs = candidate_obs.subset(slice(unit, unit + 1))
            case_id = f"seed{data_seed}_{law}_unit{unit}"
            trace_rows.extend(refinement_trace(selected_obs, neural[11], case_id, horizon=20.0))
            np.savez_compressed(output_dir / f"refinement_case_{data_seed}_{law}.npz", times=selected_obs.times,
                                loads=selected_obs.loads, sensor=selected_obs.sensor, future_load=selected_obs.future_load,
                                noise_sd=selected_obs.noise_sd, initialization_seed=11)
    # Pair at the independent data-replicate level; average initialization variation first.
    ablation_pairs = []
    for seed in seeds:
        for condition in conditions:
            records = [r for r in readout_rows if r["data_seed"] == seed and r["condition"] == condition]
            values = {weight: np.mean([r["rmse"] for r in records if r["observation_weight"] == weight]) for weight in (0., 2.)}
            ablation_pairs.append({"data_seed": seed, "condition": condition, "rmse_weight0": values[0.],
                                   "rmse_weight2": values[2.], "rmse_difference_weight2_minus0": values[2.] - values[0.]})
    clock_pairs = []
    for seed in seeds:
        for law in ("known_correct", "nonlinear_clock"):
            for condition in conditions:
                records = [r for r in clock_rows if r["data_seed"] == seed and r["law"] == law and r["condition"] == condition]
                values = {name: float(np.mean([r["rmse"] for r in records if r["model"] == name]))
                          for name in ("nominal_clock_ls", "parametric_clock_ls", "neural_clock_ls", "true_clock_ls_oracle")}
                clock_pairs.append({"data_seed": seed, "law": law, "condition": condition,
                                    **values, "neural_minus_nominal_rmse": values["neural_clock_ls"] - values["nominal_clock_ls"],
                                    "neural_minus_parametric_rmse": values["neural_clock_ls"] - values["parametric_clock_ls"]})
    final_traces = [r for r in trace_rows if r["cells"] == 96]
    refinement_summary = []
    for method in ("axis_box", "joint", "event_aligned_box"):
        rows = [r for r in final_traces if r["method"] == method]
        first_resolved = []
        for case in sorted({r["case_id"] for r in trace_rows}):
            for threshold in (0.2, 0.5, 0.8):
                resolved = [r for r in trace_rows if r["case_id"] == case and r["method"] == method and r["decision_threshold"] == threshold and r["resolved"]]
                if resolved:
                    first_resolved.append(resolved[0]["cumulative_seconds"])
        refinement_summary.append({"method": method, "cases": len(rows), "final_cells": 96,
            "mean_final_width": float(np.mean([r["upper"] - r["lower"] for r in rows])),
            "resolved": sum(r["resolved"] for r in rows),
            "wrong_resolved": sum(r["resolved"] and r["decision"] != r["reference_decision"] for r in rows),
            "inclusion_failures_all_steps": sum(not r["contains_reference"] for r in trace_rows if r["method"] == method),
            "mean_final_seconds": float(np.mean([r["cumulative_seconds"] for r in rows])),
            "mean_first_resolution_seconds_resolved_only": float(np.mean(first_resolved)) if first_resolved else None})
    summary = {
        "config": {"data_seeds": list(seeds), "initialization_seeds": list(INITIALIZATION_SEEDS),
            "n_train": 320, "n_validation": 120, "n_test_per_condition": 160, "n_posterior_per_condition": posterior_n,
            "conditions": list(conditions), "laws": ["known_correct", "nonlinear_clock"],
            "clock_steps": 700, "readout_steps": 1000, "readout_hidden": [32, 32], "clock_hidden": [8],
            "profile_validation": "sensor residual only; no validation RUL or true clock",
            "readout_validation": "supervised ID validation RUL; same rule for both observation weights",
            "posterior_horizons": list(HORIZONS), "posterior_initialization_seed": 11,
            "posterior_quadrature_orders": [128, 256],
            "posterior_quadrature": "Event-aligned k segments at conditional Gaussian CDF transitions, marginal Gaussian scales and prior/event support cuts; nominal128/256 means16/32 nodes per segment; actual counts are recorded",
            "clock_anchor": "a(0)=1 and tau(0)=0", "prior_training": "Independent training LS moments minus average known-noise LS variance; product Gaussian on broad physical support",
            "prior_oracle": "Uniform true-generator bounds explicitly privileged",
            "bounds_scope": "Uniform-generator-prior, fixed learned clock, finite floating-point numerical enclosures; no formal rounding or model-uncertainty guarantee",
            "bound_case_selection": "First 80 ID observed units; posterior failure probability closest to 0.5 at horizon20, without hidden truth",
            "data_comparison": "Identical test observations for every method within each data seed/law/condition; training information privileges are reported separately",
            "total_seconds": time.perf_counter() - start},
        "readout_ablation": {"aggregate": _aggregate_independent_data(readout_rows, ["condition", "observation_weight"], ["rmse", "sensor_reconstruction_mse"]), "paired_by_data_seed": ablation_pairs},
        "clock_comparison": {"aggregate": _aggregate_independent_data(clock_rows, ["law", "condition", "model"], ["rmse", "normalized_rmse", "clock_relative_rmse"]), "paired_by_data_seed": clock_pairs},
        "posterior_comparison": {"aggregate": _aggregate(posterior_rows, ["law", "condition", "clock", "prior"], ["rmse", "plugin_rmse", "mse_difference_vs_plugin", "brier_mean", "plugin_brier_mean"]),
            "max_rul_quadrature_delta": max(r["max_rul_quadrature_delta"] for r in posterior_rows),
            "max_probability_quadrature_delta": max(r["max_probability_quadrature_delta"] for r in posterior_rows)},
        "identifiability": finite_bin_identifiability(91), "refinement": refinement_summary,
        "conclusions": {"cumulative_exposure_is_not_original_learned_pht": True,
            "clock_and_prior_uncertainty_not_marginalized": True, "finite_bin_graph_result_does_not_identify_heldout_neural_loads": True,
            "no_real_data_or_lstm_reproduction": True, "independent_data_seed_unit": True,
            "three_data_replicates_are_exploratory_not_precise_population_inference": True}}
    _csv(output_dir / "clock_metrics.csv", clock_rows)
    _csv(output_dir / "readout_metrics.csv", readout_rows)
    _csv(output_dir / "posterior_metrics.csv", posterior_rows)
    _csv(output_dir / "data_diagnostics.csv", diagnostics)
    _csv(output_dir / "refinement_traces.csv", trace_rows)
    (output_dir / "refinement_traces.json").write_text(json.dumps(trace_rows, indent=2), encoding="utf-8")
    (output_dir / "training.json").write_text(json.dumps(training, indent=2), encoding="utf-8")
    np.savez_compressed(output_dir / "predictions.npz", **saved_predictions)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/v2/pht"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    args = parser.parse_args()
    result = run_experiment(args.output, args.seeds)
    print(json.dumps({"output": str(args.output), "seconds": result["config"]["total_seconds"],
                      "data_seeds": args.seeds, "refinement": result["refinement"]}, indent=2))
