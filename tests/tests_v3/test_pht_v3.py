"""Independent scientific contracts for matched PHT-proxy inference."""
import dataclasses
import math
import unittest

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import logsumexp, ndtr

from pht_abc_pinn_v2.pht import (
    generate_data, nominal_clock, generator_clock, exposure,
    PopulationPrior, estimate_training_prior, posterior_predict,
)
from pht_abc_pinn_v3.pht import (
    posterior_with_evidence, mix_components, profile_information,
    piecewise_rul, probe_then_plan_rul, paired_plan_bounds,
    sensor_features, conformal_quantile, identifiability_diagnostics,
)


class PHTV3Contracts(unittest.TestCase):
    def test_normalized_evidence_matches_independent_tensor_integral(self):
        train, _ = generate_data(80, 812, "nonlinear_clock")
        obs, _ = generate_data(2, 813, "nonlinear_clock")
        prior = estimate_training_prior(train, nominal_clock)
        nodes, weights = leggauss(180)
        d = prior.d_bounds[0] + (nodes + 1) * np.diff(prior.d_bounds)[0] / 2
        k = prior.k_bounds[0] + (nodes + 1) * np.diff(prior.k_bounds)[0] / 2
        wd = weights * np.diff(prior.d_bounds)[0] / 2
        wk = weights * np.diff(prior.k_bounds)[0] / 2
        zd = ndtr((prior.d_bounds[1] - prior.d_mean) / prior.d_sd) - ndtr((prior.d_bounds[0] - prior.d_mean) / prior.d_sd)
        zk = ndtr((prior.k_bounds[1] - prior.k_mean) / prior.k_sd) - ndtr((prior.k_bounds[0] - prior.k_mean) / prior.k_sd)
        lp = -.5 * ((d[:, None] - prior.d_mean) / prior.d_sd) ** 2
        lp = lp - .5 * ((k[None, :] - prior.k_mean) / prior.k_sd) ** 2
        lp -= math.log(2 * math.pi * prior.d_sd * prior.k_sd * zd * zk)
        for clock in (nominal_clock, lambda x: generator_clock(x, "nonlinear_clock")):
            result = posterior_with_evidence(obs, clock, prior, order=256)
            tau = exposure(obs, clock)
            for i in range(2):
                residual = obs.sensor[i] - d[:, None, None] - k[None, :, None] * tau[i]
                ll = -.5 * np.sum(residual ** 2, axis=2) / obs.noise_sd ** 2
                ll -= obs.sensor.shape[1] * math.log(math.sqrt(2 * math.pi) * obs.noise_sd)
                ll = np.where(d[:, None] + k[None, :] * tau[i, -1] < 1, ll, -np.inf)
                expected = logsumexp(ll + lp + np.log(wd)[:, None] + np.log(wk)[None, :])
                self.assertAlmostEqual(result["log_evidence"][i], expected, delta=2e-8)

    def test_same_single_history_posterior_agrees_with_v2(self):
        train, _ = generate_data(80, 814)
        obs, _ = generate_data(7, 815, "known_correct", "noisy")
        prior = estimate_training_prior(train, nominal_clock)
        before = posterior_predict(obs, nominal_clock, prior, order=256)
        after = posterior_with_evidence(obs, nominal_clock, prior, order=256)
        np.testing.assert_allclose(after["rul"], before["rul"], atol=1e-8, rtol=0)
        np.testing.assert_allclose(after["failure_probability"], before["failure_probability"], atol=1e-10, rtol=0)
        self.assertTrue(np.all(after["capped_rul"] <= after["rul"] + 1e-10))
        self.assertTrue(np.all(after["capped_rul"] <= 100. + 1e-10))

    def test_capped_mean_small_cap_and_alive_cdf_endpoints(self):
        obs, _ = generate_data(3, 816)
        prior = PopulationPrior("broad", (0., .3), (.01, .09))
        result = posterior_with_evidence(obs, nominal_clock, prior, horizons=(0., 1000.), cap=.01)
        np.testing.assert_allclose(result["capped_rul"], .01, atol=1e-12, rtol=0)
        np.testing.assert_allclose(result["failure_probability"][:, 0], 0., atol=1e-12, rtol=0)
        np.testing.assert_allclose(result["failure_probability"][:, 1], 1., atol=1e-12, rtol=0)

    def test_model_evidence_weights_use_normalization_and_stable_offsets(self):
        a = {"rul": np.array([2.]), "capped_rul": np.array([2.]),
             "failure_probability": np.array([[.9]]), "log_evidence": np.array([-10000.])}
        b = {"rul": np.array([8.]), "capped_rul": np.array([8.]),
             "failure_probability": np.array([[.1]]), "log_evidence": np.array([-9999.])}
        result = mix_components([a, b], [.25, .75])
        expected = np.array([.25, .75 * math.e]); expected /= expected.sum()
        np.testing.assert_allclose(result["weights"][0], expected, atol=1e-12)
        self.assertAlmostEqual(result["rul"][0], expected @ [2., 8.], delta=1e-11)
        fixed = mix_components([a, b], [.25, .75], False)
        self.assertAlmostEqual(fixed["rul"][0], 6.5)

    def test_duplicate_components_with_split_prior_leave_mixture_unchanged(self):
        obs, _ = generate_data(2, 817)
        prior = PopulationPrior("broad", (0., .3), (.01, .09))
        a = posterior_with_evidence(obs, nominal_clock, prior)
        b = posterior_with_evidence(obs, lambda x: np.exp(.9 * x), prior)
        original = mix_components([a, b], [.5, .5])
        duplicated = mix_components([a, a, b], [.25, .25, .5])
        for key in ("rul", "capped_rul", "failure_probability", "log_evidence"):
            np.testing.assert_allclose(original[key], duplicated[key], atol=1e-12)

    def test_two_observations_profile_out_clock_information(self):
        result = profile_information([0., 3.], [.3], future_load=.9)
        self.assertLess(result["profile_clock_information"], 1e-20)
        self.assertFalse(result["target_locally_identifiable"])
        self.assertIsNone(result["target_local_variance"])

    def test_goal_identifiability_changes_with_future_plan(self):
        times = np.linspace(0., 3., 8)
        same = profile_information(times, np.full(7, .3), future_load=.3)
        shift = profile_information(times, np.full(7, .3), future_load=.9)
        self.assertTrue(same["target_locally_identifiable"])
        self.assertFalse(shift["target_locally_identifiable"])
        self.assertLess(same["profile_clock_information"], 1e-20)
        varying = profile_information(times, np.linspace(-.5, .5, 7), future_load=.9)
        self.assertEqual(varying["full_information_rank"], 3)
        self.assertTrue(varying["target_locally_identifiable"])
        self.assertGreater(varying["profile_clock_information"], 0)

    def test_paired_plan_set_is_contained_in_independent_difference(self):
        obs, _ = generate_data(12, 818, "nonlinear_clock", "heldout_load")
        prior = PopulationPrior("broad", (0., .3), (.01, .09))
        result = paired_plan_bounds(obs, [nominal_clock, lambda x: np.exp(.95 * x)], prior)
        self.assertTrue(np.all(result["paired_lower"] >= result["independent_lower"] - 1e-12))
        self.assertTrue(np.all(result["paired_upper"] <= result["independent_upper"] + 1e-12))
        self.assertTrue(np.all(result["paired_upper"] >= result["paired_lower"]))

    def test_weak_identifiable_clock_direction_keeps_large_target_variance(self):
        times = np.linspace(0., 3., 8)
        pattern = np.linspace(-1., 1., 7)
        moderate = profile_information(times, .3 + 1e-3 * pattern, future_load=.9)
        weak = profile_information(times, .3 + 1e-5 * pattern, future_load=.9)
        self.assertTrue(moderate["target_locally_identifiable"])
        self.assertTrue(weak["target_locally_identifiable"])
        self.assertEqual(weak["full_information_rank"], 3)
        self.assertGreater(weak["target_local_variance"], 1000 * moderate["target_local_variance"])

    def test_schedule_inverse_and_probe_failure_branch(self):
        result = piecewise_rul(np.array([0., 1., 3., 8.]), [1., 2.], [2., 1.], 2.)
        np.testing.assert_allclose(result, [0., .5, 2., 5.])
        rul, survives = probe_then_plan_rul(np.array([.2, 1., 3.]), .5, 2., 1.)
        np.testing.assert_allclose(rul, [.1, .5, 2.5])
        self.assertEqual(survives.tolist(), [False, False, True])

    def test_equal_work_crossing_schedules_reverse_lifetime_order(self):
        diagnostics = identifiability_diagnostics()["equal_work_schedule_order"]
        self.assertGreater(diagnostics["positive_contrast_count"], 0)
        self.assertGreater(diagnostics["negative_contrast_count"], 0)
        self.assertEqual(sorted(diagnostics["loads_a"]), sorted(diagnostics["loads_b"]))

    def test_sensor_encoder_features_do_not_use_hidden_or_future_load(self):
        obs, _ = generate_data(4, 819)
        before = sensor_features(obs)
        changed = dataclasses.replace(obs, loads=obs.loads * 9, future_load=obs.future_load + 20)
        np.testing.assert_array_equal(before, sensor_features(changed))

    def test_quantile_includes_infinite_rank_edge(self):
        self.assertTrue(math.isinf(conformal_quantile([1., 2.], .1)))
        self.assertEqual(conformal_quantile(np.arange(159), .1), 143.)

    def test_invalid_positive_rate_support_rejected(self):
        obs, _ = generate_data(1, 820)
        prior = PopulationPrior("zero_rate", (0., .3), (0., .09))
        with self.assertRaises(ValueError):
            posterior_with_evidence(obs, nominal_clock, prior)


if __name__ == "__main__":
    unittest.main()
