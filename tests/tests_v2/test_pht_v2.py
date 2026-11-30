"""Scientific regression contracts for the PHT v2 follow-up (stdlib unittest)."""
import dataclasses
import inspect
import math
import unittest

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import lsq_linear
from scipy.integrate import quad
from scipy.special import ndtr

from pht_abc_pinn_v2.pht import (
    Observations, NeuralClock, PopulationPrior, constrained_ls, exposure,
    generate_data, generator_prior, generator_clock, nominal_clock, fit_neural_clock,
    estimate_training_prior, physical_predict, posterior_predict,
    finite_bin_identifiability, posterior_polygon_bounds, PolygonBoundEvaluator,
)


class PHTV2Contracts(unittest.TestCase):
    def test_observable_only_api_excludes_hidden_truth(self):
        fields = {f.name for f in dataclasses.fields(Observations)}
        self.assertEqual(fields, {"times", "loads", "sensor", "future_load", "noise_sd"})
        for function in (fit_neural_clock, estimate_training_prior, physical_predict, posterior_predict):
            self.assertFalse({"rul", "truth", "true_clock", "rate", "d0"} & set(inspect.signature(function).parameters))

    def test_exact_constrained_ls_matches_independent_convex_solver(self):
        tau = np.tile(np.linspace(0, 4, 7), (4, 1))
        sensor = np.array([-0.05 + 0.13 * tau[0], 0.4 + 0.01 * tau[0],
                           0.1 - 0.03 * tau[0], 0.12 + 0.05 * tau[0]])
        d, k = constrained_ls(tau, sensor)
        for i in range(4):
            design = np.column_stack((np.ones(7), tau[i]))
            reference = lsq_linear(design, sensor[i], bounds=([0, 0.01], [0.3, 0.09]), tol=1e-14)
            self.assertLess(abs(np.sum((design @ np.array([d[i], k[i]]) - sensor[i]) ** 2) - 2 * reference.cost), 1e-11)

    def test_positive_reference_anchor_and_monotone_exposure(self):
        clock = NeuralClock(11)
        rng = np.random.default_rng(9)
        for parameter in clock.net.parameters:
            parameter += rng.normal(0, 0.2, parameter.shape)
        self.assertEqual(float(clock(np.array([0.0]))[0]), 1.0)
        self.assertTrue(np.all(clock(np.linspace(-4, 4, 201)) > 0))
        obs, _ = generate_data(4, 8)
        tau = exposure(obs, clock)
        self.assertTrue(np.all(tau[:, 0] == 0))
        self.assertTrue(np.all(np.diff(tau, axis=1) > 0))

    def test_profile_gradient_matches_finite_difference(self):
        obs, _ = generate_data(12, 94, "nonlinear_clock")
        clock = NeuralClock(29)
        clock.net.parameters[-2][...] = np.linspace(-0.04, 0.04, 8)[:, None]
        clock.objective_gradient(obs)
        gradients = [g.copy() for g in clock.net.gradients]
        for p_index, element in ((0, (0, 2)), (1, (4,)), (2, (3, 0)), (3, (0,))):
            parameter = clock.net.parameters[p_index]
            original = parameter[element]
            eps = 1e-6
            parameter[element] = original + eps
            plus = clock.objective_gradient(obs)
            parameter[element] = original - eps
            minus = clock.objective_gradient(obs)
            parameter[element] = original
            self.assertAlmostEqual((plus - minus) / (2 * eps), gradients[p_index][element], delta=2e-5)

    def test_posterior_matches_independent_tensor_quadrature_for_rul(self):
        obs, _ = generate_data(2, 112)
        prior = generator_prior()
        result = posterior_predict(obs, nominal_clock, prior, (10., 20.), 256)
        nodes, weights = leggauss(180)
        d = 0.05 + (nodes + 1) * 0.15 / 2
        k = 0.02 + (nodes + 1) * 0.04 / 2
        tau = exposure(obs, nominal_clock)
        for i in range(2):
            predicted = d[:, None, None] + k[None, :, None] * tau[i]
            sse = np.sum((predicted - obs.sensor[i]) ** 2, axis=2)
            likelihood = np.exp(-0.5 * (sse - sse.min()) / obs.noise_sd ** 2)
            w = likelihood * weights[:, None] * weights[None, :]
            rul = ((1 - d[:, None]) / k[None, :] - tau[i, -1]) / nominal_clock(obs.future_load)[i]
            expected = np.sum(w * rul) / w.sum()
            self.assertAlmostEqual(result["rul"][i], expected, delta=2e-9)
        self.assertTrue(np.all(np.diff(result["failure_probability"], axis=1) >= -1e-14))

    def test_training_prior_unchanged_when_test_sensor_changes(self):
        train, _ = generate_data(60, 33)
        test, _ = generate_data(4, 34)
        first = estimate_training_prior(train, nominal_clock)
        test.sensor[:] = 100
        second = estimate_training_prior(train, nominal_clock)
        self.assertEqual(first, second)
        self.assertEqual(first.name, "training_moment_gaussian")
        self.assertNotEqual(first.d_bounds, generator_prior().d_bounds)

    def test_finite_graph_gauge_is_observationally_identical(self):
        result = finite_bin_identifiability()
        self.assertEqual(result["connected"]["matrix_rank"], 7)
        self.assertEqual(result["disconnected"]["matrix_rank"], 6)
        counterexample = result["disconnected_gauge_counterexample"]
        self.assertLess(counterexample["max_observed_rate_difference"], 1e-15)
        self.assertGreater(abs(counterexample["future_rul_at_current_damage_0p4_original"] - counterexample["future_rul_at_current_damage_0p4_alternative"]), 1)

    def test_event_aligned_enclosure_contains_reference_and_improves_same_partition(self):
        obs, _ = generate_data(1, 57)
        reference = posterior_predict(obs, nominal_clock, generator_prior(), (20.,), 512)["failure_probability"][0, 0]
        rectangles = [(0.05, 0.125, 0.02, 0.04), (0.125, 0.2, 0.02, 0.04),
                      (0.05, 0.125, 0.04, 0.06), (0.125, 0.2, 0.04, 0.06)]
        results = {m: posterior_polygon_bounds(obs, nominal_clock, 20., rectangles, m)
                   for m in ("axis_box", "joint", "event_aligned_box")}
        for r in results.values():
            self.assertLessEqual(r["lower"] - 2e-8, reference)
            self.assertGreaterEqual(r["upper"] + 2e-8, reference)
        self.assertLessEqual(results["event_aligned_box"]["upper"], results["joint"]["upper"] + 1e-9)
        self.assertGreaterEqual(results["event_aligned_box"]["lower"], results["joint"]["lower"] - 1e-9)
        self.assertLessEqual(results["joint"]["upper"], results["axis_box"]["upper"] + 1e-9)
        self.assertGreaterEqual(results["joint"]["lower"], results["axis_box"]["lower"] - 1e-9)

    def test_posterior_alive_condition_excludes_negative_rul(self):
        obs, _ = generate_data(8, 45, "nonlinear_clock", "heldout_load")
        prior = PopulationPrior("broad", (0, .3), (.01, .09))
        result = posterior_predict(obs, lambda x: np.exp(0.7 * x + 0.5 * x ** 2 + .25 * np.sin(3 * x)), prior, (0., 1000.), 256)
        self.assertTrue(np.all(result["rul"] >= 0))
        np.testing.assert_allclose(result["failure_probability"][:, 0], 0., atol=1e-13)
        np.testing.assert_allclose(result["failure_probability"][:, 1], 1., atol=1e-13)

    def test_cached_refinement_reuses_only_fixed_case_extrema(self):
        obs, _ = generate_data(1, 57)
        evaluator = PolygonBoundEvaluator(obs, nominal_clock, 20.)
        coarse = [(0.05, 0.2, 0.02, 0.06)]
        first = evaluator(coarse)
        repeated = evaluator(coarse)
        self.assertGreater(first["polygon_evaluations"], 0)
        self.assertEqual(repeated["polygon_evaluations"], 0)
        self.assertEqual((first["lower"], first["upper"]), (repeated["lower"], repeated["upper"]))
        fine = [(0.05, 0.125, 0.02, 0.06), (0.125, 0.2, 0.02, 0.06)]
        cached = evaluator(fine)
        fresh = posterior_polygon_bounds(obs, nominal_clock, 20., fine)
        self.assertEqual((cached["lower"], cached["upper"]), (fresh["lower"], fresh["upper"]))

    def test_future_only_load_shift_breaks_scale_cancellation_control(self):
        obs, truth = generate_data(40, 991, "nonlinear_clock", "future_load_shift")
        self.assertTrue(np.all(obs.loads >= -0.6))
        self.assertTrue(np.all(obs.loads <= 0.6))
        self.assertTrue(np.all(obs.future_load >= 0.8))
        self.assertTrue(np.all(obs.future_load <= 1.1))
        self.assertTrue(np.all(truth.rul > 0))

    def test_event_aligned_failure_quadrature_matches_adaptive_reference(self):
        """Regression for the observed 0.0688 global-rule probability discrepancy."""
        clock = lambda load: generator_clock(load, "nonlinear_clock")
        train, _ = generate_data(80, 113, "nonlinear_clock")
        priors = [generator_prior(), estimate_training_prior(train, clock)]
        horizons = (0., 5., 10., 20., 1000.)
        for ci, condition in enumerate(("noisy", "heldout_load", "heldout_noisy", "future_load_shift")):
            obs, _ = generate_data(1, 194 + ci, "nonlinear_clock", condition)
            t = exposure(obs, clock)[0]
            y = obs.sensor[0]
            speed = clock(obs.future_load)[0]
            d_fit, k_fit = constrained_ls(t[None, :], y[None, :])
            center_sse = float(np.sum((y - d_fit[0] - k_fit[0] * t) ** 2))
            for prior in priors:
                predicted = posterior_predict(obs, clock, prior, horizons, 128)["failure_probability"][0]
                precision = len(y) / obs.noise_sd ** 2
                if prior.d_sd is not None:
                    precision += 1 / prior.d_sd ** 2
                sd = 1 / math.sqrt(precision)

                def integrand(k, horizon=None):
                    y_minus = y - k * t
                    numerator = float(y_minus.sum() / obs.noise_sd ** 2)
                    if prior.d_mean is not None:
                        numerator += prior.d_mean / prior.d_sd ** 2
                    mean = numerator / precision
                    log_density = -.5 * (float(np.sum((y_minus - mean) ** 2)) - center_sse) / obs.noise_sd ** 2
                    if prior.d_mean is not None:
                        log_density -= .5 * ((mean - prior.d_mean) / prior.d_sd) ** 2
                    if prior.k_mean is not None:
                        log_density -= .5 * ((k - prior.k_mean) / prior.k_sd) ** 2
                    lower = prior.d_bounds[0]
                    upper = min(prior.d_bounds[1], 1 - k * t[-1])
                    if horizon is not None:
                        lower = max(lower, 1 - k * (t[-1] + speed * horizon))
                    if upper <= lower:
                        return 0.
                    a, b = (lower - mean) / sd, (upper - mean) / sd
                    mass = ndtr(-a) - ndtr(-b) if a > 0 else ndtr(b) - ndtr(a)
                    return math.exp(log_density) * sd * math.sqrt(2 * math.pi) * max(0., mass)

                knots = [k_fit[0] + offset for offset in (-.02, -.01, 0., .01, .02)]
                knots = [k for k in knots if prior.k_bounds[0] < k < prior.k_bounds[1]]
                normalization = quad(integrand, *prior.k_bounds, epsabs=1e-13, epsrel=1e-10, points=knots, limit=300)[0]
                for hi, horizon in enumerate(horizons):
                    total = t[-1] + speed * horizon
                    cuts = knots + [(1 - d) / total for d in prior.d_bounds]
                    cuts = sorted({k for k in cuts if prior.k_bounds[0] < k < prior.k_bounds[1]})
                    numerator = quad(lambda k: integrand(k, horizon), *prior.k_bounds,
                                     epsabs=1e-13, epsrel=1e-10, points=cuts, limit=300)[0]
                    self.assertAlmostEqual(predicted[hi], numerator / normalization, delta=2e-8)

    def test_clock_prior_conflict_truncated_tail_keeps_rul_quadrature_stable(self):
        obs, _ = generate_data(160, 303112, "nonlinear_clock", "heldout_load")
        obs = obs.subset(slice(0, 80))
        coarse = posterior_predict(obs, nominal_clock, generator_prior(), order=128)
        fine = posterior_predict(obs, nominal_clock, generator_prior(), order=512)
        np.testing.assert_allclose(coarse["rul"], fine["rul"], atol=1e-9, rtol=0)
        np.testing.assert_allclose(coarse["failure_probability"], fine["failure_probability"], atol=1e-10, rtol=0)


if __name__ == "__main__":
    unittest.main()
